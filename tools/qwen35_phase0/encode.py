# Q0 of docs/plans/QWEN35_ENCODER_PLAN.ja.md: the text rows of a generation from
# Qwen3.5-9B, the H3 LoRA and the H3 projection, computed with PyTorch from
# what the engine's own text encoder was given (H3_TEXT_INPUT_DUMP), for the
# engine to read back (H3_TEXT_ROWS_FILE).
#
#   python -I encode.py --base <Qwen3.5-9B dir> --projection <file>
#        [--lora <file>] [--lora-strength 1.0] [--device mps|cpu]
#        [--weights <state dict .safetensors>] [--tag <name>]
#        <dump dir> [<dump dir> ...]
#   python -I encode.py --base <Qwen3.5 dir> --key <file> --tag <name>
#        [--stream] <dump dir> [<dump dir> ...]
#
# Each <dump dir> gets rows_<tag>.safetensors (`embedding` BF16 [rows, 5120],
# `tags` U8 [rows], `ids` I32 [rows]) and rows_<tag>.json (how the rows
# compare with the 32B's own, which the dump holds). --tag defaults to the
# projection's and the LoRA's names.
#
# Written from the published description of the method, not from the
# ComfyUI node's code (GPL-3.0):
#   - no chat template: `<Picture n>: <|vision_start|>` picture rows
#     `<|vision_end|>` per picture, then the prompt;
#   - pictures at the size the engine gives them (no resizing);
#   - h = the output of layer `tap` (the projection's metadata), counted
#     from 1, with no final norm;
#   - rows = (z @ W + mlp(z)) * std_out + mean_out, z = (h - mean_in) / std_in,
#     in F32; mlp is Linear, GELU, Linear;
#   - the LoRA is added to the weights (W += strength * alpha / rank * B @ A,
#     alpha = rank where the file names none);
#   - tags: 0 for a picture's rows and its two boundary rows, 1 otherwise.
# Only the first `tap` layers are built, so the 24 GB Mac holds the model in
# BF16 (about 11.6 GB). --weights replaces the language layers' and the
# vision tower's weights with another state dict of the same names (a
# dequantized GGUF, see gguf_state.py).
#
# --key is the other method (Alissonerdx/TE-PK-Minimax-H3, "Plato's Key"):
# an unchanged Qwen3.5 of any size, every layer and the final norm, and one
# matrix fitted in closed form: rows = (h - donor_mean) @ R * scale +
# target_mean. No LoRA, no MLP. Written from the model card's formula and
# the key file's own metadata (donor_layer -1), not from the node's code
# (GPL-3.0). The same inputs as above. --stream reads each layer's weights
# from the files for its own forward only: the whole 9B (32 layers, 17 GB)
# does not fit a 24 GB Mac otherwise. It gives the same rows.
import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForConditionalGeneration

H3_WIDTH = 5120


def load_model(base, tap, device):
    config = AutoConfig.from_pretrained(base)
    text = config.text_config
    if tap is None:                     # every layer (the key method)
        tap = text.num_hidden_layers
    assert tap <= text.num_hidden_layers, (tap, text.num_hidden_layers)
    text.num_hidden_layers = tap
    text.layer_types = list(text.layer_types)[:tap]
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        base, config=config, dtype=torch.bfloat16)
    model.lm_head = torch.nn.Identity()
    model.eval()
    return model.to(device), config


def replace_weights(model, path):
    """Another state dict over the same names; what it lacks stays."""
    state = load_file(path)
    own = model.state_dict()
    used = 0
    for name, value in state.items():
        if name not in own:
            continue
        assert own[name].shape == value.shape, (name, own[name].shape, value.shape)
        own[name].copy_(value.to(own[name].dtype))
        used += 1
    print("replaced %d of %d tensors from %s" % (used, len(own), path))
    return used


def add_lora(model, path, strength):
    with safe_open(path, "pt") as f:
        metadata = f.metadata() or {}
    state = load_file(path)
    prefixes = sorted({name.rsplit(".", 1)[0] for name in state if name.endswith(".lora_A")})
    changed = 0
    for prefix in prefixes:
        a = state[prefix + ".lora_A"].float()
        b = state[prefix + ".lora_B"].float()
        rank = a.shape[0]
        alpha = float(state[prefix + ".alpha"]) if prefix + ".alpha" in state \
            else float(metadata.get("alpha", rank))
        weight = model.get_submodule(prefix).weight
        delta = (b @ a) * (strength * alpha / rank)
        assert delta.shape == weight.shape, (prefix, delta.shape, weight.shape)
        with torch.no_grad():
            weight.copy_((weight.float().cpu() + delta).to(weight.dtype))
        changed += 1
    print("LoRA %s: %d modules, metadata %s, strength %g" % (
        os.path.basename(path), changed, metadata, strength))
    return changed


def load_streamed(base, device):
    """The whole model with one layer's weights in memory at a time: the
    embedding, the vision tower and the final norm are loaded as usual (a
    one-layer model), the layers are built without memory, and each one's
    weights are read from the release's files for its own forward only."""
    model, config = load_model(base, 1, "cpu")
    model.to(device)
    full = AutoConfig.from_pretrained(base)
    with torch.device("meta"):
        empty = Qwen3_5ForConditionalGeneration(full)
    language = model.model.language_model
    language.layers = empty.model.language_model.layers
    for text in (config.text_config, language.config, model.config.text_config):
        text.num_hidden_layers = full.text_config.num_hidden_layers
        text.layer_types = list(full.text_config.layer_types)
    del empty
    model.eval()
    files = [safe_open(path, "pt") for path in
             sorted(glob.glob(os.path.join(base, "model.safetensors-*.safetensors")))]
    where = {name: f for f in files for name in f.keys()}

    def before(module, args, kwargs):
        module.away = {}
        for name, placeholder in list(module.named_parameters()):
            owner, _, leaf = name.rpartition(".")
            owner = module.get_submodule(owner) if owner else module
            full_name = "%s%d.%s" % ("model.language_model.layers.", module.number, name)
            value = where[full_name].get_tensor(full_name)
            assert value.shape == placeholder.shape, (full_name, value.shape, placeholder.shape)
            module.away[name] = (owner, leaf, placeholder)
            # BF16 like the rest (the release keeps a few tensors in F32)
            owner._parameters[leaf] = torch.nn.Parameter(
                value.to(device, torch.bfloat16), requires_grad=False)

    def after(module, args, kwargs, output):
        for owner, leaf, placeholder in module.away.values():
            owner._parameters[leaf] = placeholder
        module.away = None
        if device == "mps":
            torch.mps.empty_cache()

    for number, layer in enumerate(language.layers):
        assert not list(layer.buffers()), "a layer with buffers"
        layer.number = number
        layer.register_forward_pre_hook(before, with_kwargs=True)
        layer.register_forward_hook(after, with_kwargs=True)
    return model, config


def load_key(path):
    with safe_open(path, "pt") as f:
        metadata = f.metadata() or {}
        tensors = {name: f.get_tensor(name).float() for name in f.keys()}
    assert all(name in tensors for name in ("R", "donor_mean", "target_mean", "scale")), sorted(tensors)
    assert tensors["R"].shape[1] == H3_WIDTH, tensors["R"].shape
    assert int(metadata.get("donor_layer", -1)) == -1 and metadata.get("method") == "ridge", metadata
    return tensors, metadata


def project_key(hidden, key):
    return (hidden.float() - key["donor_mean"]) @ key["R"] * key["scale"] + key["target_mean"]


def load_projection(path):
    with safe_open(path, "pt") as f:
        metadata = f.metadata() or {}
        tensors = {name: f.get_tensor(name).float() for name in f.keys()}
    need = ("W", "mean_in", "std_in", "mean_out", "std_out")
    assert all(name in tensors for name in need), sorted(tensors)
    assert tensors["W"].shape[1] == H3_WIDTH, tensors["W"].shape
    return int(metadata["tap"]), tensors, metadata


def project(hidden, p):
    z = (hidden.float() - p["mean_in"]) / p["std_in"]
    y = z @ p["W"]
    if "mlp.0.weight" in p:
        inner = torch.nn.functional.gelu(z @ p["mlp.0.weight"].T + p["mlp.0.bias"])
        y = y + inner @ p["mlp.2.weight"].T + p["mlp.2.bias"]
    return y * p["std_out"] + p["mean_out"]


def patches_of(pixels, patch=16, temporal=2, merge=2):
    """[3, H, W] in [0,1] to the vision tower's rows: normalized with mean
    and std 0.5, the frame repeated `temporal` times, patches in the order
    of their 2x2 merge groups (Qwen2-VL's layout)."""
    channels, height, width = pixels.shape
    gh, gw = height // patch, width // patch
    assert height % (patch * merge) == 0 and width % (patch * merge) == 0, (height, width)
    x = (pixels - 0.5) / 0.5
    x = x[None].repeat(temporal, 1, 1, 1)
    x = x.reshape(1, temporal, channels, gh // merge, merge, patch, gw // merge, merge, patch)
    x = x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return x.reshape(gh * gw, channels * temporal * patch * patch), (1, gh, gw)


def read_dump(directory):
    summary = dict(line.split() for line in open(os.path.join(directory, "inputs.txt")))
    prompt = open(os.path.join(directory, "prompt.txt"), encoding="utf-8").read()
    images = []
    for n in range(1, int(summary["images"]) + 1):
        height, width = map(int, open(os.path.join(directory, "image_%d.txt" % n)).read().split())
        pixels = np.fromfile(os.path.join(directory, "image_%d.f32" % n), dtype=np.float32)
        images.append(torch.from_numpy(pixels.reshape(3, height, width).copy()))
    rows, width = int(summary["rows"]), int(summary["width"])
    reference = np.fromfile(os.path.join(directory, "rows.bf16"), dtype=np.uint16)
    reference = torch.from_numpy(reference.reshape(rows, width).copy()).view(torch.bfloat16).float()
    tags = torch.from_numpy(np.fromfile(os.path.join(directory, "tags.u8"), dtype=np.uint8).copy())
    return prompt, images, reference, tags


def spans_of(tags):
    """Runs of tag 0: (start, end) of each picture, boundary rows included."""
    spans, start = [], None
    for index, tag in enumerate(tags.tolist() + [1]):
        if tag == 0 and start is None:
            start = index
        elif tag != 0 and start is not None:
            spans.append((start, index))
            start = None
    return spans


def cosine(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)


def summary_of(values):
    values = values.float()
    return {"mean": round(values.mean().item(), 4),
            "median": round(values.median().item(), 4),
            "min": round(values.min().item(), 4)}


def compare(rows, tags, reference, reference_tags):
    """The 9B rows against the 32B's. Picture rows pair one to one (the
    same grid). Text rows do not (two tokenizers), so the text is compared
    as the mean row of each stretch between pictures."""
    out = {"rows": int(rows.shape[0]), "rows_32b": int(reference.shape[0]),
           "first_row_norm": round(rows[0].norm().item(), 2),
           "first_row_norm_32b": round(reference[0].norm().item(), 2),
           "first_row_cosine": round(cosine(rows[0], reference[0]).item(), 4)}
    text = tags == 1
    text_ref = reference_tags == 1
    out["text_row_norm_median"] = round(rows[text][1:].norm(dim=-1).median().item(), 2) \
        if text.sum() > 1 else None
    out["text_row_norm_median_32b"] = round(reference[text_ref][1:].norm(dim=-1).median().item(), 2) \
        if text_ref.sum() > 1 else None
    ours, theirs = spans_of(tags), spans_of(reference_tags)
    out["pictures"] = []
    if len(ours) == len(theirs):
        for (a, b), (c, d) in zip(ours, theirs):
            if b - a != d - c:
                out["pictures"].append({"rows": b - a, "rows_32b": d - c})
                continue
            similar = cosine(rows[a + 1:b - 1], reference[c + 1:d - 1])
            out["pictures"].append({
                "rows": b - a - 2, "cosine": summary_of(similar),
                "norm_median": round(rows[a + 1:b - 1].norm(dim=-1).median().item(), 2),
                "norm_median_32b": round(reference[c + 1:d - 1].norm(dim=-1).median().item(), 2),
                "start_cosine": round(cosine(rows[a], reference[c]).item(), 4),
                "end_cosine": round(cosine(rows[b - 1], reference[d - 1]).item(), 4)})
    # The stretches of text: before, between and after the pictures. The
    # very first row is left out of the first stretch (it is compared alone).
    def stretches(spans, count):
        edges = [0] + [edge for span in spans for edge in span] + [count]
        return [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]
    out["text_stretches"] = []
    a_list, b_list = stretches(ours, rows.shape[0]), stretches(theirs, reference.shape[0])
    if len(a_list) == len(b_list):
        for index, ((a, b), (c, d)) in enumerate(zip(a_list, b_list)):
            if index == 0:
                a, c = a + 1, c + 1
            if b <= a or d <= c:
                continue
            stretch = {
                "rows": b - a, "rows_32b": d - c,
                "mean_row_cosine": round(cosine(rows[a:b].mean(0), reference[c:d].mean(0)).item(), 4)}
            # The two tokenizers often cut a text the same way; only then
            # do the rows pair one to one (still unchecked token by token).
            if b - a == d - c:
                stretch["row_cosine_if_same_cut"] = summary_of(cosine(rows[a:b], reference[c:d]))
            out["text_stretches"].append(stretch)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--projection")
    parser.add_argument("--key")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--lora")
    parser.add_argument("--lora-strength", type=float, default=1.0)
    parser.add_argument("--weights")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--tag")
    parser.add_argument("dumps", nargs="+")
    args = parser.parse_args()

    assert bool(args.projection) != bool(args.key), "one of --projection and --key"
    captured = {}

    def capture(name):
        return lambda module, inputs, output: captured.__setitem__(
            name, output[0] if isinstance(output, tuple) else output)

    if args.key:
        assert args.tag and not args.lora, "--key takes --tag and no LoRA"
        key, key_metadata = load_key(args.key)
        tag, tap = args.tag, None
        print("key", key_metadata.get("donor_model"), "tag", tag)
        if args.stream:
            assert not args.weights
            model, config = load_streamed(args.base, args.device)
        else:
            model, config = load_model(args.base, None, "cpu")
            if args.weights:
                replace_weights(model, args.weights)
            model.to(args.device)
        assert config.text_config.hidden_size == key["R"].shape[0], "the key is for another model"
        assert config.text_config.num_hidden_layers == int(key_metadata["donor_num_layers"])
        layers = model.model.language_model.layers
        model.model.language_model.norm.register_forward_hook(capture("hidden"))
        layers[-1].register_forward_hook(capture("before_norm"))
        width = key["R"].shape[0]
        seen = {"hidden": torch.zeros(width, dtype=torch.float64),
                "before_norm": torch.zeros(width, dtype=torch.float64), "rows": 0, "cosine": []}
    else:
        tap, projection, projection_metadata = load_projection(args.projection)
        tag = args.tag or (os.path.basename(args.projection).split("projection_")[-1].split(".")[0] +
                           ("" if args.lora else "_nolora"))
        print("tap", tap, "tag", tag)
        model, config = load_model(args.base, tap, "cpu")
        if args.weights:
            replace_weights(model, args.weights)
        if args.lora and args.lora_strength != 0.0:
            add_lora(model, args.lora, args.lora_strength)
        model.to(args.device)
        layers = model.model.language_model.layers
        assert len(layers) == tap
        layers[tap - 1].register_forward_hook(capture("hidden"))
        width = projection["mean_in"].shape[0]
    tokenizer = AutoTokenizer.from_pretrained(args.base)

    start, end, pad = config.vision_start_token_id, config.vision_end_token_id, config.image_token_id
    for directory in args.dumps:
        directory = directory.rstrip("/")
        if not os.path.exists(os.path.join(directory, "inputs.txt")):
            print("no dump in", directory)
            continue
        prompt, images, reference, reference_tags = read_dump(directory)
        ids, tags, pixel_rows, grids = [], [], [], []
        for number, pixels in enumerate(images, 1):
            label = tokenizer.encode("<Picture %d>: " % number, add_special_tokens=False)
            rows, grid = patches_of(pixels)
            count = grid[1] * grid[2] // 4
            ids += label + [start] + [pad] * count + [end]
            tags += [1] * len(label) + [0] * (count + 2)
            pixel_rows.append(rows)
            grids.append(grid)
        text_ids = tokenizer.encode(prompt, add_special_tokens=False)
        assert text_ids, "the prompt is empty"
        ids += text_ids
        tags += [1] * len(text_ids)
        input_ids = torch.tensor([ids], device=args.device)
        inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids),
                  "use_cache": False}
        if images:
            inputs["pixel_values"] = torch.cat(pixel_rows).to(args.device, torch.bfloat16)
            inputs["image_grid_thw"] = torch.tensor(grids, device=args.device)
            inputs["mm_token_type_ids"] = (input_ids == pad).int()
        with torch.no_grad():
            model.model(**inputs)
        hidden = captured.pop("hidden")[0].float().cpu()
        assert hidden.shape == (len(ids), width), hidden.shape
        if args.key:
            before = captured.pop("before_norm")[0].float().cpu()
            text = torch.tensor(tags) == 1
            seen["hidden"] += hidden[text].double().sum(0)
            seen["before_norm"] += before[text].double().sum(0)
            seen["rows"] += int(text.sum())
            rows = project_key(hidden, key)
            if rows.shape[0] == reference.shape[0]:      # the same check, by the rows themselves
                other = project_key(before, key)
                seen["cosine"].append((cosine(rows[text], reference[text]).median().item(),
                                       cosine(other[text], reference[text]).median().item()))
        else:
            rows = project(hidden, projection)
        assert torch.isfinite(rows).all()
        tags = torch.tensor(tags, dtype=torch.uint8)
        out = os.path.join(directory, "rows_%s.safetensors" % tag)
        save_file({"embedding": rows.to(torch.bfloat16).contiguous(), "tags": tags,
                   "ids": torch.tensor(ids, dtype=torch.int32)}, out)
        report = compare(rows, tags, reference, reference_tags)
        report.update({"tag": tag, "projection": os.path.basename(args.projection or args.key),
                       "lora": os.path.basename(args.lora) if args.lora else None,
                       "lora_strength": args.lora_strength if args.lora else None,
                       "weights": args.weights, "pictures_given": len(images),
                       "prompt_tokens": len(text_ids)})
        json.dump(report, open(os.path.join(directory, "rows_%s.json" % tag), "w"),
                  indent=1, ensure_ascii=False)
        print(directory, json.dumps({k: report[k] for k in (
            "rows", "rows_32b", "first_row_norm", "first_row_norm_32b",
            "first_row_cosine", "text_stretches", "pictures")}, ensure_ascii=False), flush=True)
    if args.key and seen["rows"]:
        # Which output the key was fitted on: its donor_mean is the mean of
        # that output over the fitting prompts, so the right one lies close.
        for name in ("hidden", "before_norm"):
            mean = (seen[name] / seen["rows"]).float()
            print("mean of %s over %d text rows against the key's donor_mean: cosine %.4f, norm %.2f against %.2f" % (
                "the final norm's output" if name == "hidden" else "the last layer's output",
                seen["rows"], cosine(mean, key["donor_mean"]).item(), mean.norm().item(),
                key["donor_mean"].norm().item()))
        if seen["cosine"]:
            both = torch.tensor(seen["cosine"])
            print("text rows against the 32B's, median cosine per case: from the final norm's output "
                  "%.4f, from the last layer's output %.4f (%d cases)" % (
                      both[:, 0].mean().item(), both[:, 1].mean().item(), both.shape[0]))


if __name__ == "__main__":
    main()
