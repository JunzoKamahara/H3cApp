#!/usr/bin/env python3
"""Fitted matrices against 9B+projection+LoRA on prompts none of the
fitting prompts share words with (docs/plans/QWEN35_ENCODER_PLAN.ja.md, A.9).

    fresh_compare.py --cases <dir of dump-like folders> --rows <dir of the 32B's rows>
                     --h3-tokenizer <dir> --qwen35 <Qwen3.5 folder>
                     <name>=<key>@<Qwen3-VL folder> ...

Per prompt and method: the per-row cosine to the 32B's rows outside and
inside <d>...</d>, (a) on the rows Qwen3.5 cuts like the 32B (so 9B+LoRA
is measured on the same rows) and (b) on every row (the matrices only).
"""
import argparse
import json
import os

import torch
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

OPEN, CLOSE = 151669, 151670


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--h3-tokenizer", required=True)
    parser.add_argument("--qwen35", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    cos = torch.nn.functional.cosine_similarity
    big = AutoTokenizer.from_pretrained(args.h3_tokenizer)
    small = AutoTokenizer.from_pretrained(args.qwen35)
    cases = sorted(os.listdir(args.cases))
    data = {}
    for case in cases:
        prompt = open(os.path.join(args.cases, case, "prompt.txt"), encoding="utf-8").read()
        with safe_open(os.path.join(args.rows, "q0_%s.safetensors" % case), "pt") as f:
            ids, rows32 = f.get_tensor("ids").tolist(), f.get_tensor("embedding").float()
        enc = big(prompt, add_special_tokens=False, return_offsets_mapping=True)
        assert enc["input_ids"] == ids, case
        cut32 = [tuple(p) for p in enc["offset_mapping"]]
        cut = [tuple(p) for p in small(prompt, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]
        spans, at = [], 0
        while "<d>" in prompt[at:]:
            start = prompt.index("<d>", at) + 3
            end = prompt.index("</d>", start)
            spans.append((start, end))
            at = end
        inside = [any(a <= p[0] and p[1] <= b for a, b in spans) for p in cut32]
        usable = [j for j in range(1, len(ids)) if ids[j] not in (OPEN, CLOSE)]
        where32 = {p: j for j, p in enumerate(cut32)}
        pairs = [(i, where32[p]) for i, p in enumerate(cut) if p in where32 and where32[p] in usable]
        data[case] = dict(ids=ids, rows32=rows32, inside=inside, usable=usable, pairs=pairs, rows={})
        v2 = os.path.join(args.cases, case, "rows_v2.safetensors")
        with safe_open(v2, "pt") as f:
            data[case]["v2"] = f.get_tensor("embedding").float()
    names = ["v2"]
    loaded = {}
    for item in args.keys:
        name, rest = item.split("=", 1)
        key_path, model_path = rest.split("@", 1)
        names.append(name)
        with safe_open(key_path, "pt") as f:
            meta = f.metadata()
            key = {k: f.get_tensor(k).float() for k in f.keys()}
        layers = json.loads(meta["layers"])
        if model_path not in loaded:
            loaded.clear()
            model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, dtype=torch.bfloat16)
            loaded[model_path] = model.to(args.device).eval()
        model = loaded[model_path]
        swap = {}
        if meta.get("tags") == "quotes":
            tok = AutoTokenizer.from_pretrained(model_path)
            swap = {OPEN: tok.encode("“", add_special_tokens=False)[0],
                    CLOSE: tok.encode("”", add_special_tokens=False)[0]}
        for case in cases:
            ids = data[case]["ids"]
            input_ids = torch.tensor([[swap.get(v, v) for v in ids]], device=args.device)
            with torch.no_grad():
                out = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False,
                            output_hidden_states=True, logits_to_keep=1)
            hidden = torch.cat([out.hidden_states[v][0].float().cpu() for v in layers], dim=-1)
            rows = ((hidden - key["mean_in"]) / key["std_in"]) @ key["W"] * key["std_out"] + key["mean_out"]
            rows[0] = key["sink_out"]
            data[case]["rows"][name] = rows

    def value(rows, rows32, chosen):
        if not chosen:
            return None
        a = [i for i, _ in chosen]
        b = [j for _, j in chosen]
        return cos(rows[a], rows32[b], dim=-1).median().item()

    table = {}
    print("%-10s %-6s %s" % ("case", "part", "  ".join("%12s" % n for n in names)))
    for case in cases:
        d = data[case]
        for part, flag in (("out", False), ("in<d>", True)):
            sub = [(i, j) for i, j in d["pairs"] if d["inside"][j] == flag]
            full = [(j, j) for j in d["usable"] if d["inside"][j] == flag]
            if not full:
                continue
            cells = []
            for name in names:
                rows = d["v2"] if name == "v2" else d["rows"][name]
                # 9B+LoRA rows follow Qwen3.5's cut; a matrix's rows follow the 32B's.
                a = value(rows, d["rows32"], sub if name == "v2" else [(j, j) for _, j in sub])
                b = None if name == "v2" else value(rows, d["rows32"], full)
                table.setdefault(case, {}).setdefault(part, {})[name] = {"paired": a, "all": b,
                                                                           "paired_rows": len(sub), "all_rows": len(full)}
                cells.append(("%.3f" % a if a is not None else "  -  ") + ("/%.3f" % b if b is not None else "      "))
            print("%-10s %-6s %s   (%d of %d rows pair)" % (case, part, "  ".join("%12s" % c for c in cells),
                                                           len(sub), len(full)))
    json.dump(table, open(os.path.join(os.path.dirname(args.cases.rstrip("/")), "compare.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
