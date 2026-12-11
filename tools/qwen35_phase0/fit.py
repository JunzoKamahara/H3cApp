#!/usr/bin/env python3
"""A matrix from a small Qwen3-VL's hidden states to the rows H3's
Qwen3-VL-32B gives (docs/plans/QWEN35_ENCODER_PLAN.ja.md, A.9): ridge regression
solved in closed form, on one layer or on several layers side by side.

    fit.py --features <collect.py's dir> --index <prompts/index.json>
           --layers 28 | 0,14,28 [--plain] [--lambdas 0.003,0.03,0.3]
           [--part 0.5] [--out <key.safetensors>] [--report <json>]

    rows = ((hidden - mean_in) / std_in) @ W * std_out + mean_out
    rows[0] = sink_out

`hidden` is the chosen layers' hidden states side by side (the same as
adding each layer's own product). mean/std are per channel over the rows
fitted on; --plain leaves the scaling out (std 1), which is the published
keys' formula. The first row of every prompt is left out of the fit and
written as the 32B's mean first row. lambda is relative to the mean
diagonal of the Gram matrix and is chosen on prompts held out of the fit
(one in ten); the cases of cases.json (kind "q0") are only measured.
--part fits on that share of the prompts only: if the held-out closeness
still rises from 0.5 to 1, more prompts will help.
"""
import argparse
import hashlib
import json
import os

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

OPEN, CLOSE = 151669, 151670


def cosine(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--layers", required=True)
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--lambdas", default="0.001,0.003,0.01,0.03,0.1,0.3")
    parser.add_argument("--part", type=float, default=1.0)
    parser.add_argument("--out")
    parser.add_argument("--report")
    args = parser.parse_args()
    torch.set_num_threads(8)

    meta = json.load(open(os.path.join(args.features, "meta.json")))
    kinds = json.load(open(args.index))
    layers = [int(v) for v in args.layers.split(",")]
    columns = [meta["layers"].index(v) for v in layers]
    store = np.load(os.path.join(args.features, "X.npy"), mmap_mode="r")
    names, starts = meta["names"], meta["starts"]
    total, width = starts[-1], meta["width"]

    # The 32B's rows and, per row: its prompt, whether it is the first row,
    # a tag, or inside <d>...</d>.
    target = torch.empty(total, 5120)
    prompt_of = np.empty(total, dtype=np.int64)
    first = np.zeros(total, dtype=bool)
    tag = np.zeros(total, dtype=bool)
    inside = np.zeros(total, dtype=bool)
    for index, name in enumerate(names):
        with safe_open(os.path.join(meta["rows"], name + ".safetensors"), "pt") as f:
            rows, ids = f.get_tensor("embedding").float(), f.get_tensor("ids").tolist()
        a, b = starts[index], starts[index + 1]
        assert rows.shape[0] == b - a, name
        target[a:b] = rows
        prompt_of[a:b] = index
        first[a] = True
        opened = False
        for offset, value in enumerate(ids):
            if value in (OPEN, CLOSE):
                tag[a + offset] = True
                opened = value == OPEN
            elif opened:
                inside[a + offset] = True
    kind_of = np.array([kinds[name] for name in names])
    digest = np.array([int(hashlib.sha1(name.encode()).hexdigest(), 16) for name in names], dtype=object)
    held = np.array([value % 10 == 0 for value in digest])
    unused = np.array([(value // 10) % 1000 >= args.part * 1000 for value in digest]) & ~held
    split = np.where(kind_of == "q0", 2, np.where(held, 1, np.where(unused, 3, 0)))[prompt_of]
    # 0 fitted on, 1 held out, 2 q0, 3 left out by --part
    fit_rows = np.flatnonzero((split == 0) & ~first)
    print("%d prompts, %d rows; fitted on %d rows of %d prompts, held out %d prompts, q0 %d"
          % (len(names), total, len(fit_rows), int(((kind_of != "q0") & ~held & ~unused).sum()),
             int(((kind_of != "q0") & held).sum()), int((kind_of == "q0").sum())))

    def hidden(rows):
        block = np.asarray(store[rows])[:, columns]
        return torch.from_numpy(block.astype(np.float32)).reshape(len(rows), -1)

    size = len(layers) * width
    chunk = 4096
    # Means and deviations over the fitted rows.
    total_in = torch.zeros(size, dtype=torch.float64)
    square_in = torch.zeros(size, dtype=torch.float64)
    for at in range(0, len(fit_rows), chunk):
        x = hidden(fit_rows[at:at + chunk]).double()
        total_in += x.sum(0)
        square_in += (x * x).sum(0)
    count = len(fit_rows)
    mean_in = total_in / count
    std_in = (square_in / count - mean_in ** 2).clamp_min(1e-12).sqrt()
    y = target[fit_rows].double()
    mean_out = y.mean(0)
    std_out = y.std(0).clamp_min(1e-6)
    del y
    if args.plain:
        std_in = torch.ones_like(std_in)
        std_out = torch.ones_like(std_out)

    gram = torch.zeros(size, size, dtype=torch.float64)
    cross = torch.zeros(size, 5120, dtype=torch.float64)
    for at in range(0, len(fit_rows), chunk):
        rows = fit_rows[at:at + chunk]
        x = (hidden(rows).double() - mean_in) / std_in
        y = (target[rows].double() - mean_out) / std_out
        gram += x.T @ x
        cross += x.T @ y
    gram /= count
    cross /= count
    scale = gram.diagonal().mean().item()

    def predict(weights, rows):
        out = torch.empty(len(rows), 5120)
        for at in range(0, len(rows), chunk):
            x = (hidden(rows[at:at + chunk]).double() - mean_in) / std_in
            out[at:at + chunk] = ((x @ weights) * std_out + mean_out).float()
        return out

    def measure(weights, rows):
        if len(rows) == 0:
            return None
        got, want = predict(weights, rows), target[rows]
        similar = cosine(got, want)
        scaled = cosine((got - mean_out.float()) / std_out.float(), (want - mean_out.float()) / std_out.float())
        return {"rows": int(len(rows)), "cos_median": round(similar.median().item(), 4),
                "cos_p10": round(similar.quantile(0.1).item(), 4), "cos_min": round(similar.min().item(), 4),
                "cos_scaled_median": round(scaled.median().item(), 4),
                "norm_ratio_median": round((got.norm(dim=-1) / want.norm(dim=-1)).median().item(), 4)}

    held_rows = np.flatnonzero((split == 1) & ~first)
    best = None
    table = []
    for value in [float(v) for v in args.lambdas.split(",")]:
        factor = torch.linalg.cholesky(gram + value * scale * torch.eye(size, dtype=torch.float64))
        weights = torch.cholesky_solve(cross, factor)
        fitted = measure(weights, fit_rows[::7])
        result = measure(weights, held_rows) or fitted    # a trial with nothing held out
        table.append({"lambda": value, "fitted": fitted, "held": result})
        print("lambda %-6g fitted cos %.4f | held out cos median %.4f p10 %.4f scaled %.4f norm %.3f"
              % (value, fitted["cos_median"], result["cos_median"], result["cos_p10"],
                 result["cos_scaled_median"], result["norm_ratio_median"]), flush=True)
        if best is None or result["cos_median"] > best[1]["cos_median"]:
            best = (value, result, weights)
    value, _, weights = best
    print("chosen lambda", value)

    groups = {}
    not_first = ~first
    for kind in sorted(set(kind_of)):
        if kind == "q0":
            continue
        chosen = (split == 1) & not_first & (kind_of[prompt_of] == kind)
        groups["held " + kind] = measure(weights, np.flatnonzero(chosen & ~inside & ~tag))
        if (chosen & inside).any():
            groups["held " + kind + " inside <d>"] = measure(weights, np.flatnonzero(chosen & inside))
            groups["held " + kind + " tags"] = measure(weights, np.flatnonzero(chosen & tag))
    for index, name in enumerate(names):
        if kind_of[index] != "q0":
            continue
        chosen = (prompt_of == index) & not_first
        groups[name] = measure(weights, np.flatnonzero(chosen & ~inside & ~tag))
        if (chosen & inside).any():
            groups[name + " inside <d>"] = measure(weights, np.flatnonzero(chosen & inside))
    for name, result in groups.items():
        if result:
            print("  %-30s rows %5d  cos median %.4f p10 %.4f min %.4f  scaled %.4f  norm %.3f"
                  % (name, result["rows"], result["cos_median"], result["cos_p10"], result["cos_min"],
                     result["cos_scaled_median"], result["norm_ratio_median"]))

    sink = target[np.flatnonzero((split == 0) & first)].mean(0)
    description = {"model": os.path.basename(meta["model"]), "layers": layers, "depth": meta["depth"],
                   "tags": meta["tags"], "plain": args.plain, "lambda": value, "part": args.part,
                   "fitted_rows": int(count), "held": best[1]}
    if args.report:
        json.dump({"description": description, "lambdas": table, "groups": groups},
                  open(args.report, "w"), indent=1)
    if args.out:
        metadata = {"format": "h3capp_text_ridge_v1", "model": description["model"],
                    "layers": json.dumps(layers), "depth": str(meta["depth"]), "tags": meta["tags"],
                    "lambda": repr(value), "standardized": str(not args.plain).lower(),
                    "fitted_rows": str(count)}
        if len(layers) == 1 and layers[0] < meta["depth"]:
            metadata["tap"] = str(layers[0])     # what the engine's H3_TEXT_PROJECTION reads
        save_file({"W": weights.float().contiguous(), "mean_in": mean_in.float(), "std_in": std_in.float(),
                   "mean_out": mean_out.float(), "std_out": std_out.float(), "sink_out": sink.contiguous()},
                  args.out, metadata=metadata)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
