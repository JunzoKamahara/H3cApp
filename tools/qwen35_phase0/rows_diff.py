#!/usr/bin/env python3
"""Two files of text rows (`embedding` BF16 [rows, 5120], optional `ids`):
the engine's against the reference computation's. Per-row cosine and
relative difference (|a - b| / |b|), the first row apart.

    rows_diff.py <engine.safetensors> <reference.safetensors> [...pairs]
"""
import sys

import torch
from safetensors import safe_open


def load(path):
    with safe_open(path, "pt") as f:
        keys = set(f.keys())
        rows = f.get_tensor("embedding").float()
        ids = f.get_tensor("ids").long() if "ids" in keys else None
    return rows, ids


def main():
    paths = sys.argv[1:]
    assert paths and len(paths) % 2 == 0, __doc__
    for at in range(0, len(paths), 2):
        a, ids_a = load(paths[at])
        b, ids_b = load(paths[at + 1])
        line = "%s: %d rows vs %d" % (paths[at].rsplit("/", 1)[-1], a.shape[0], b.shape[0])
        if ids_a is not None and ids_b is not None:
            line += ", ids %s" % ("same" if torch.equal(ids_a, ids_b) else "DIFFER")
        if a.shape != b.shape:
            print(line, "- shapes differ")
            continue
        cos = torch.nn.functional.cosine_similarity(a[1:], b[1:], dim=-1)
        rel = (a[1:] - b[1:]).norm(dim=-1) / b[1:].norm(dim=-1)
        first = torch.nn.functional.cosine_similarity(a[:1], b[:1], dim=-1).item()
        print("%s; cosine median %.5f min %.5f; relative difference median %.4f max %.4f; first row %.5f"
              % (line, cos.median(), cos.min(), rel.median(), rel.max(), first))


if __name__ == "__main__":
    main()
