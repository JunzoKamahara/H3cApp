#!/usr/bin/env python3
"""An MLX conversion of Qwen3.5 (mlx-community's -MLX-4bit) as a state dict
under the BF16 release's names and values, for encode.py --weights: the
rows from the quantized weights, computed by the reference.

    mlx_state.py --mlx <folder> --base <BF16 release folder> --out <file>
                 [--layers 20]

What an MLX conversion changes (mlx-lm's sanitize), undone here: affine
quantization (q * scale + bias per group, packed in uint32), the RMSNorm
scales stored as 1 + w (the gated norm of the linear attention excepted),
the short convolution stored [C, K, 1] instead of [C, 1, K], and the names
(language_model.model.* for model.language_model.*). Only the language
model's first --layers layers and the embedding are written. Each tensor
is compared with the release's to report the quantization error.
"""
import argparse
import json
import os

import torch
from safetensors import safe_open
from safetensors.torch import save_file

NORMS = ("input_layernorm.weight", "post_attention_layernorm.weight",
         "q_norm.weight", "k_norm.weight")


def dequantize(packed, scales, biases, bits, group):
    rows, words = packed.shape
    per = 32 // bits
    shifts = torch.arange(per, dtype=torch.int64) * bits
    values = (packed.to(torch.int64).unsqueeze(-1) >> shifts) & ((1 << bits) - 1)
    values = values.reshape(rows, words * per).float()
    columns = values.shape[1]
    values = values.reshape(rows, columns // group, group)
    out = values * scales.float().unsqueeze(-1) + biases.float().unsqueeze(-1)
    return out.reshape(rows, columns)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlx", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--layers", type=int, default=20)
    args = parser.parse_args()
    config = json.load(open(os.path.join(args.mlx, "config.json")))
    quant = config["quantization"]
    bits, group = quant["bits"], quant["group_size"]
    mlx_map = json.load(open(os.path.join(args.mlx, "model.safetensors.index.json")))["weight_map"]
    base_map = json.load(open(os.path.join(args.base, "model.safetensors.index.json")))["weight_map"]

    def mlx(name):
        with safe_open(os.path.join(args.mlx, mlx_map[name]), "pt") as f:
            return f.get_tensor(name)

    def base(name):
        with safe_open(os.path.join(args.base, base_map[name]), "pt") as f:
            return f.get_tensor(name)

    wanted = ["model.language_model.embed_tokens.weight"]
    wanted += [n for n in base_map if n.startswith("model.language_model.layers.")
               and int(n.split(".")[3]) < args.layers]
    out, errors = {}, []
    for name in sorted(wanted):
        source = "language_model.model." + name[len("model.language_model."):]
        stem = source[:-len(".weight")] if source.endswith(".weight") else source
        if stem + ".scales" in mlx_map:
            value = dequantize(mlx(source), mlx(stem + ".scales"), mlx(stem + ".biases"), bits, group)
        else:
            value = mlx(source).float()
            if name.endswith(NORMS) or name.endswith("language_model.norm.weight"):
                value = value - 1.0
            if name.endswith("conv1d.weight"):
                value = value.permute(0, 2, 1)
        reference = base(name)
        value = value.reshape(reference.shape)
        error = ((value - reference.float()).norm() / reference.float().norm()).item()
        errors.append((error, name))
        out[name] = value.to(reference.dtype).contiguous()
    save_file(out, args.out)
    errors.sort()
    print("wrote %s: %d tensors; relative error median %.4f, largest %.4f (%s)"
          % (args.out, len(out), errors[len(errors) // 2][0], errors[-1][0], errors[-1][1]))


if __name__ == "__main__":
    main()
