#!/usr/bin/env python3
"""The 32B's text rows from the unquantized (BF16) release, for prompts the
engine already cut: is a Q4_K_M encoder the reason a prompt is lost?

The 32B does not fit in 24 GB, so the layers are read one at a time (from
a network share if need be) and every prompt goes through a layer before
the next is read. The rows are the output of layer <depth> (50 for H3, no
final norm), from the engine's own token IDs, text only (all three rope
axes at 0..n-1).

    rows_bf16.py --model <text_encoder folder> --rows <dir of q0_<id>.safetensors>
                 [--depth 50] [--tag 32bf16] [--device mps] <id> [<id> ...]

Writes $Q0_OUT/<id>/rows_<tag>.safetensors (embedding BF16, tags U8 ones)
for run.py gen <tag>, and prints the closeness to the engine's rows.
"""
import argparse
import json
import os
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextDecoderLayer, Qwen3VLTextRotaryEmbedding

OUT = os.environ.get("Q0_OUT", os.path.expanduser("~/H3cApp-models/qwen35/q0"))
PREFIX = "model.language_model."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--depth", type=int, default=50)
    parser.add_argument("--tag", default="32bf16")
    parser.add_argument("--device", default="mps")
    parser.add_argument("cases", nargs="+")
    args = parser.parse_args()

    config = Qwen3VLTextConfig(**json.load(open(os.path.join(args.model, "config.json")))["text_config"])
    config._attn_implementation = "sdpa"
    where = json.load(open(os.path.join(args.model, "model.safetensors.index.json")))["weight_map"]

    def tensors(prefix):
        out = {}
        for shard in sorted({where[k] for k in where if k.startswith(prefix)}):
            with safe_open(os.path.join(args.model, shard), "pt") as f:
                for name in f.keys():
                    if name.startswith(prefix):
                        out[name[len(prefix):]] = f.get_tensor(name)
        return out

    device = torch.device(args.device)
    ids, engine = {}, {}
    for case in args.cases:
        with safe_open(os.path.join(args.rows, "q0_%s.safetensors" % case), "pt") as f:
            ids[case] = f.get_tensor("ids").long()
            engine[case] = f.get_tensor("embedding").float()

    embed = tensors(PREFIX + "embed_tokens.")["weight"]
    hidden = {case: embed[ids[case]].unsqueeze(0).to(device) for case in args.cases}
    del embed
    rotary = Qwen3VLTextRotaryEmbedding(config).to(device)
    position = {}
    for case in args.cases:
        n = len(ids[case])
        pid = torch.arange(n, device=device).view(1, 1, n).expand(3, 1, n)
        position[case] = (pid, rotary(hidden[case], pid))

    started = time.time()
    with torch.no_grad():
        for index in range(args.depth):
            layer = Qwen3VLTextDecoderLayer(config, index)
            layer.load_state_dict(tensors(PREFIX + "layers.%d." % index))
            layer.to(device=device, dtype=torch.bfloat16).eval()
            for case in args.cases:
                pid, embeddings = position[case]
                out = layer(hidden[case], attention_mask=None, position_ids=pid, position_embeddings=embeddings)
                hidden[case] = out[0] if isinstance(out, tuple) else out
            del layer
            if device.type == "mps":
                torch.mps.empty_cache()
            print("layer %d (%.0f s)" % (index, time.time() - started), flush=True)

    cosine = torch.nn.functional.cosine_similarity
    for case in args.cases:
        rows = hidden[case][0].float().cpu()
        values = cosine(rows[1:], engine[case][1:], dim=-1)
        print("%s: %d rows, vs the engine's Q4_K_M median %.4f p10 %.4f min %.4f, first row %.4f" % (
            case, rows.shape[0], values.median(), values.quantile(0.1), values.min(),
            cosine(rows[:1], engine[case][:1], dim=-1).item()), flush=True)
        directory = os.path.join(OUT, case)
        os.makedirs(directory, exist_ok=True)
        save_file({"embedding": rows.to(torch.bfloat16).contiguous(),
                   "tags": torch.ones(rows.shape[0], dtype=torch.uint8)},
                  os.path.join(directory, "rows_%s.safetensors" % args.tag))


if __name__ == "__main__":
    main()
