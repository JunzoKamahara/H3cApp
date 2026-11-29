#!/usr/bin/env python3
"""The hidden states of a small Qwen3-VL for the prompts the 32B's rows were
written for (build/bin/h3_text_rows_batch), to fit a matrix on (fit.py).
Text only. The token IDs are the engine's own, so each row has its partner
in the 32B's rows.

    collect.py --model <Qwen3-VL folder> --rows <dir of the 32B's rows>
               --out <dir> [--layers 0,8,16,...] [--tags keep|quotes]
               [--device mps]

--layers are indices into transformers' hidden_states: 0 is the token
embedding, k the output of layer k, and the last one (the number of layers)
is given after the final norm. Default: nine spread over the depth.

--tags: H3's <d> and </d> (151669, 151670) are two unused, identical rows
of a stock Qwen3-VL's embedding table. "keep" feeds them as they are;
"quotes" feeds an opening and a closing double quotation mark in their
places (one token each, so the rows still pair one to one).

Writes <out>/X.npy (float16 [rows, layers, width], row 0 of every prompt
included) and <out>/meta.json (names, the first row of each, the layers).
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

OPEN, CLOSE = 151669, 151670


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--layers")
    parser.add_argument("--tags", default="keep", choices=("keep", "quotes"))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--only", help="a prefix of the names to take (for a trial)")
    args = parser.parse_args()

    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16)
    model.to(args.device).eval()
    depth = model.config.text_config.num_hidden_layers
    width = model.config.text_config.hidden_size
    if args.layers:
        layers = [int(v) for v in args.layers.split(",")]
    else:
        layers = sorted(set([0] + [round(depth * f) for f in (0.29, 0.43, 0.57, 0.71, 0.86)] +
                            [depth - 2, depth - 1, depth]))
    assert all(0 <= v <= depth for v in layers), layers
    swap = {}
    if args.tags == "quotes":
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        for tag, mark in ((OPEN, "“"), (CLOSE, "”")):
            ids = tokenizer.encode(mark, add_special_tokens=False)
            assert len(ids) == 1, (mark, ids)
            swap[tag] = ids[0]

    names = sorted(name[:-len(".safetensors")] for name in os.listdir(args.rows)
                   if name.endswith(".safetensors") and (not args.only or name.startswith(args.only)))
    prompts = []
    for name in names:
        with safe_open(os.path.join(args.rows, name + ".safetensors"), "np") as f:
            prompts.append(f.get_tensor("ids").astype(np.int64))
    starts = np.cumsum([0] + [len(ids) for ids in prompts])
    os.makedirs(args.out, exist_ok=True)
    store = np.lib.format.open_memmap(os.path.join(args.out, "X.npy"), mode="w+", dtype=np.float16,
                                      shape=(int(starts[-1]), len(layers), width))
    started = time.time()
    with torch.no_grad():
        for index, ids in enumerate(prompts):
            fed = np.array([swap.get(int(v), int(v)) for v in ids])
            input_ids = torch.from_numpy(fed)[None].to(args.device)
            out = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                        use_cache=False, output_hidden_states=True, logits_to_keep=1)
            hidden = torch.stack([out.hidden_states[v][0] for v in layers], dim=1)
            store[starts[index]:starts[index + 1]] = hidden.float().cpu().numpy().astype(np.float16)
            if (index + 1) % 50 == 0 or index + 1 == len(prompts):
                print("%d of %d, %d s" % (index + 1, len(prompts), time.time() - started), flush=True)
    store.flush()
    json.dump({"model": os.path.abspath(args.model), "names": names, "starts": [int(v) for v in starts],
               "layers": layers, "depth": depth, "width": width, "tags": args.tags,
               "rows": os.path.abspath(args.rows)},
              open(os.path.join(args.out, "meta.json"), "w"))
    print("wrote", args.out, store.shape, "layers", layers)


if __name__ == "__main__":
    main()
