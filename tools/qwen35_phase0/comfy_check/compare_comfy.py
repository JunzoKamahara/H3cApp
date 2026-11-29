#!/usr/bin/env python3
"""Rows a ComfyUI loader gave (written by the h3capp_rows node) against
H3cApp's for the same prompt and key, and against H3's own 32B.

    compare_comfy.py <comfy rows.safetensors> <reference dir> <prompt id> <key>

<key> is 4b, 2b or 4b4layer (the reference files <id>_<key>.safetensors);
<id>_32b.safetensors is H3's Qwen3-VL-32B. Prints the row counts, and where
they agree the per-row cosine and relative difference (first row apart),
the first row's cosine and norm, and the mean row's cosine. Where the
counts differ (another tokenization, a template, a dropped first row) it
also compares the rows aligned at the end.
"""
import sys

import torch
from safetensors import safe_open


def load(path, name=None):
    with safe_open(path, "pt") as f:
        keys = list(f.keys())
        name = name or ("embedding" if "embedding" in keys else "embedding_0")
        rows = f.get_tensor(name).float()
        ids = f.get_tensor("ids").tolist() if "ids" in keys else None
    return rows.reshape(-1, rows.shape[-1]), ids


def report(label, a, b):
    cos = torch.nn.functional.cosine_similarity
    line = "%-22s rows %d vs %d" % (label, a.shape[0], b.shape[0])
    if a.shape == b.shape and a.shape[0] > 1:
        c = cos(a[1:], b[1:], dim=-1)
        r = (a[1:] - b[1:]).norm(dim=-1) / b[1:].norm(dim=-1)
        line += "; row cosine median %.5f min %.5f; relative difference median %.4f" % (
            c.median(), c.min(), r.median())
    line += "; first row cosine %.4f, norm %.0f vs %.0f; mean row cosine %.4f" % (
        cos(a[:1], b[:1], dim=-1).item(), a[0].norm(), b[0].norm(),
        cos(a.mean(0, keepdim=True), b.mean(0, keepdim=True), dim=-1).item())
    print(line)
    if a.shape[0] != b.shape[0]:
        n = min(a.shape[0], b.shape[0]) - 1
        c = cos(a[-n:], b[-n:], dim=-1)
        print("%-22s the last %d rows aligned: cosine median %.5f min %.5f" % ("", n, c.median(), c.min()))


def main():
    comfy_path, folder, case, key = sys.argv[1:5]
    comfy, _ = load(comfy_path)
    ours, ids = load("%s/%s_%s.safetensors" % (folder, case, key))
    native, _ = load("%s/%s_32b.safetensors" % (folder, case))
    print("%s, key %s: H3cApp's token IDs %d (<d> = 151669 at %s)" % (
        case, key, len(ids), [i for i, v in enumerate(ids) if v == 151669]))
    report("ComfyUI vs H3cApp", comfy, ours)
    report("ComfyUI vs 32B", comfy, native)
    report("H3cApp vs 32B", ours, native)


if __name__ == "__main__":
    main()
