#!/usr/bin/env python3
"""A matrix of fit.py (format h3capp_text_ridge_v1) rewritten in
the published Plato's Key layout (format platos_key_v3_streaming_ridge, as
the keys of Alissonerdx/TE-PK-Minimax-H3 are stored), for one file that
H3cApp and loaders of those keys both read.

    to_pk.py --key <fit.py key> --report <fit.py report .json>
             --donor-model <HF id> --out <file> [--no-sink]

The arithmetic is unchanged: fit.py's standardization is folded into R,

    ((h - mean_in) / std_in) @ W * std_out + mean_out
      = (h - donor_mean) @ R * scale + target_mean,
    R = diag(1 / std_in) W diag(std_out), donor_mean = mean_in,
    target_mean = mean_out, scale = 1.

donor_layer is the hidden state's number in transformers' hidden_states
(0 the embedding, k the input of layer k, donor_num_layers the output
after the final norm). A matrix over several hidden states has
donor_layers, a JSON list, instead: R, donor_mean are the layers' blocks
one under the other. sink_out (the 32B's measured
first row) is kept as an extra tensor unless --no-sink; h3capp_tags says
how H3's <d> and </d> were fed when fitting. The written file is checked
against the original on random hidden states.
"""
import argparse
import json

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--donor-model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--no-sink", action="store_true")
    args = parser.parse_args()

    with safe_open(args.key, "pt") as f:
        meta = f.metadata()
        key = {name: f.get_tensor(name).double() for name in f.keys()}
    assert meta.get("format") == "h3capp_text_ridge_v1", meta.get("format")
    layers = json.loads(meta["layers"])
    report = json.load(open(args.report))
    held = report["description"]["held"]

    r = key["W"] / key["std_in"][:, None] * key["std_out"][None, :]
    tensors = {"R": r.float().contiguous(), "donor_mean": key["mean_in"].float().contiguous(),
               "target_mean": key["mean_out"].float().contiguous(),
               "scale": torch.ones(1, dtype=torch.float32)}
    if not args.no_sink:
        tensors["sink_out"] = key["sink_out"].float().contiguous()
    metadata = {
        "format": "platos_key_v3_streaming_ridge",
        "method": "ridge",
        "donor_model": args.donor_model,
        "donor_num_layers": meta["depth"],
        "target_layer": "50_unnormalized",
        "target_model": "Qwen/Qwen3-VL-32B-Instruct (MiniMax-H3 native layer 50 unnormalized, 5120-dim)",
        "d_donor": str(r.shape[0]),
        "d_target": str(r.shape[1]),
        "align_mode": "token",
        "lambda": meta["lambda"],
        "standardized_folded": "true",
        "num_samples": meta["fitted_rows"],
        "val_samples": str(held["rows"]),
        "val_cosine_median": str(held["cos_median"]),
        "val_cosine_p10": str(held["cos_p10"]),
        "first_row": "sink_out" if not args.no_sink else "projected",
        "h3capp_tags": meta["tags"],
        "h3capp_source_format": "h3capp_text_ridge_v1",
    }
    if len(layers) == 1:
        metadata.update({"donor_layer": str(layers[0]), "tap_layer": str(layers[0]),
                         "tap_tag": "layer%d" % layers[0]})
    else:
        # Several hidden states side by side: R's rows are the layers'
        # blocks in this order (the same as adding each layer's product).
        metadata["donor_layers"] = json.dumps(layers)
    save_file(tensors, args.out, metadata=metadata)

    # The same rows from both files, on hidden states around the donor's.
    torch.manual_seed(0)
    h = key["mean_in"] + torch.randn(64, r.shape[0], dtype=torch.float64) * key["std_in"]
    before = ((h - key["mean_in"]) / key["std_in"]) @ key["W"] * key["std_out"] + key["mean_out"]
    with safe_open(args.out, "pt") as f:
        written = {name: f.get_tensor(name).double() for name in f.keys()}
    after = (h - written["donor_mean"]) @ written["R"] * written["scale"] + written["target_mean"]
    difference = ((after - before).norm(dim=-1) / before.norm(dim=-1)).max().item()
    print("wrote %s: R %s, layers %s of %s; largest relative difference %.2e"
          % (args.out, tuple(r.shape), layers, metadata["donor_num_layers"], difference))
    assert difference < 1e-5, difference


if __name__ == "__main__":
    main()
