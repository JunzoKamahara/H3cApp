#!/usr/bin/env python3
"""The closeness of rows encode.py wrote (Qwen3.5: projection + LoRA, the
published keys) to the 32B's, measured as fit.py measures a fitted matrix:
per-row cosine, the first row and the <d>, </d> rows left out, the rows
inside <d>...</d> apart. Qwen3.5 cuts some text other than the 32B, so a
row is compared only where both cut the same characters (paired by
character offsets); the share that pairs is printed.

    baseline.py --rows <dir of q0_<id>.safetensors> --h3-tokenizer <dir>
                --qwen35 <Qwen3.5 folder> <tag> [<tag> ...]

The tags are those of $Q0_OUT/<id>/rows_<tag>.safetensors.
"""
import argparse
import os

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

OUT = os.environ.get("Q0_OUT", os.path.expanduser("~/H3cApp-models/qwen35/q0"))


def offsets(tokenizer, text):
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return encoded["input_ids"], [tuple(pair) for pair in encoded["offset_mapping"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", required=True)
    parser.add_argument("--h3-tokenizer", required=True)
    parser.add_argument("--qwen35", required=True)
    parser.add_argument("tags", nargs="+")
    args = parser.parse_args()
    big = AutoTokenizer.from_pretrained(args.h3_tokenizer)
    small = AutoTokenizer.from_pretrained(args.qwen35)
    cosine = torch.nn.functional.cosine_similarity
    for name in sorted(os.listdir(args.rows)):
        case = name[len("q0_"):-len(".safetensors")]
        directory = os.path.join(OUT, case)
        prompt_path = os.path.join(directory, "prompt.txt")
        if not os.path.exists(prompt_path):
            continue
        prompt = open(prompt_path, encoding="utf-8").read()
        with safe_open(os.path.join(args.rows, name), "pt") as f:
            ids32, rows32 = f.get_tensor("ids").tolist(), f.get_tensor("embedding").float()
        check, cut32 = offsets(big, prompt)
        if check != ids32:
            print(case, "the 32B's token IDs differ from the tokenizer's: skipped")
            continue
        _, cut = offsets(small, prompt)
        where32 = {pair: index for index, pair in enumerate(cut32)}
        inside_spans = []
        at = 0
        while "<d>" in prompt[at:]:
            start = prompt.index("<d>", at) + 3
            end = prompt.index("</d>", start)
            inside_spans.append((start, end))
            at = end
        tag_ids = {big.convert_tokens_to_ids("<d>"), big.convert_tokens_to_ids("</d>")}

        def where(pair):
            return any(a <= pair[0] and pair[1] <= b for a, b in inside_spans)

        pairs = [(i, where32[pair]) for i, pair in enumerate(cut) if pair in where32 and where32[pair] != 0
                 and ids32[where32[pair]] not in tag_ids and pair[1] > pair[0]]
        outside = [p for p in pairs if not where(cut32[p[1]])]
        inside = [p for p in pairs if where(cut32[p[1]])]
        total_out = sum(1 for j, pair in enumerate(cut32) if j and ids32[j] not in tag_ids and not where(pair))
        total_in = sum(1 for j, pair in enumerate(cut32) if ids32[j] not in tag_ids and where(pair))
        line = "%-4s pairs %d/%d outside" % (case, len(outside), total_out)
        if total_in:
            line += ", %d/%d inside <d>" % (len(inside), total_in)
        print(line)
        for tag in args.tags:
            path = os.path.join(directory, "rows_%s.safetensors" % tag)
            if not os.path.exists(path):
                continue
            with safe_open(path, "pt") as f:
                rows = f.get_tensor("embedding").float()
            if rows.shape[0] != len(cut):
                print("   %-8s %d rows for %d tokens: not text only, skipped" % (tag, rows.shape[0], len(cut)))
                continue
            text = ""
            for label, chosen in (("outside", outside), ("inside <d>", inside)):
                if not chosen:
                    continue
                values = cosine(rows[[i for i, _ in chosen]], rows32[[j for _, j in chosen]], dim=-1)
                text += "  %s median %.4f p10 %.4f min %.4f" % (
                    label, values.median(), values.quantile(0.1) if len(values) > 1 else values.min(), values.min())
            print("   %-8s%s" % (tag, text))


if __name__ == "__main__":
    main()
