#!/usr/bin/env python3
"""Two folders of rows build/bin/h3_text_rows_batch wrote (two machines,
two builds, two copies of the weights): for every file both have, whether
the token IDs are the same and how close the rows are.

    compare_rows.py <dir a> <dir b>
"""
import os
import sys

import torch
from safetensors import safe_open


def read(path):
    with safe_open(path, "pt") as f:
        return f.get_tensor("embedding").float(), f.get_tensor("ids").tolist()


def main():
    a, b = sys.argv[1:3]
    names = sorted(set(os.listdir(a)) & set(os.listdir(b)))
    worst = 1.0
    for name in names:
        if not name.endswith(".safetensors"):
            continue
        rows_a, ids_a = read(os.path.join(a, name))
        rows_b, ids_b = read(os.path.join(b, name))
        if ids_a != ids_b:
            print("%-28s DIFFERENT TOKEN IDS (%d and %d)" % (name, len(ids_a), len(ids_b)))
            worst = 0.0
            continue
        similar = torch.nn.functional.cosine_similarity(rows_a, rows_b, dim=-1)
        relative = (rows_a - rows_b).norm(dim=-1) / rows_b.norm(dim=-1)
        worst = min(worst, similar.min().item())
        print("%-28s %4d rows  %s  cosine min %.6f  relative difference median %.4f%% max %.4f%%"
              % (name, len(ids_a), "identical" if torch.equal(rows_a, rows_b) else "close    ",
                 similar.min(), relative.median() * 100, relative.max() * 100))
    print("lowest cosine over all rows: %.6f" % worst)


if __name__ == "__main__":
    main()
