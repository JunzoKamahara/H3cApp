#!/usr/bin/env python3
"""L1 of docs/plans/PROMPT_PLAN.ja.md: h3_llm against the transformers reference
(reference.py), case by case.

    PY=~/H3cApp-models/ph3-venv/bin/python
    $PY tools/prompt_l1/compare_native.py --model-dir <folder> \
        --reference ~/H3cApp-models/prompt-l1/reference/qwen3vl-4b-mps-bfloat16 \
        --h3-llm ~/H3cApp-models/prompt-l1/build/bin/h3_llm

For each case:
- chat IDs: h3_llm's own chat form and tokenizer against transformers'
  apply_chat_template, token for token;
- incremental: the last prompt token's logits from one pass of the whole
  prompt against (all but the last) then (the last), inside h3_llm;
- teacher forcing: h3_llm fed the reference's greedy tokens; every step's
  logits against the reference's: largest and mean absolute difference, and
  whether the top token agrees (with the reference's top-1/top-2 margin
  where it does not);
- free greedy: how many of h3_llm's own greedy tokens match the reference's
  before the first difference.
Prints a Markdown table and writes it beside the reference (native.md).
"""
import argparse
import json
import os
import subprocess
import tempfile

import numpy


def run(h3_llm, arguments, cwd):
    done = subprocess.run([h3_llm] + arguments, capture_output=True, text=True, cwd=cwd)
    if done.returncode != 0:
        raise SystemExit("h3_llm failed: %s" % done.stderr.strip())
    return json.loads(done.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--h3-llm", required=True)
    parser.add_argument("--capacity", type=int, default=6144)
    arguments = parser.parse_args()
    binary = os.path.abspath(os.path.expanduser(arguments.h3_llm))
    cwd = os.path.dirname(binary)  # h3_shaders.metal sits beside it
    reference = os.path.expanduser(arguments.reference)
    rows = []
    for name in sorted(f[:-5] for f in os.listdir(reference)
                       if f.endswith(".json") and not f.startswith("native")):
        with open(os.path.join(reference, name + ".json"), encoding="utf-8") as handle:
            ref = json.load(handle)
        vocab = ref["vocab"]
        ref_logits = numpy.fromfile(os.path.join(reference, name + ".logits.f32"),
                                    dtype=numpy.float32).reshape(-1, vocab)
        common = ["--model", arguments.model_dir, "--capacity", str(arguments.capacity)]
        chat = run(binary, common + ["--system", os.path.join(reference, name + ".system.txt"),
                                     "--user", os.path.join(reference, name + ".user.txt"),
                                     "--max-new", "1"], cwd)
        with tempfile.TemporaryDirectory() as scratch:
            prompt = os.path.join(scratch, "prompt.txt")
            teacher = os.path.join(scratch, "teacher.txt")
            logits_path = os.path.join(scratch, "logits.f32")
            with open(prompt, "w") as handle:
                handle.write(" ".join(map(str, ref["prompt_ids"])))
            with open(teacher, "w") as handle:
                handle.write(" ".join(map(str, ref["greedy"])))
            forced = run(binary, common + ["--ids", prompt, "--teacher", teacher,
                                           "--logits-out", logits_path, "--check-incremental"], cwd)
            native_logits = numpy.fromfile(logits_path, dtype=numpy.float32).reshape(-1, vocab)
            free = run(binary, common + ["--ids", prompt, "--max-new", str(len(ref["greedy"]))], cwd)
        steps = min(len(native_logits), len(ref_logits))
        gap = numpy.abs(native_logits[:steps] - ref_logits[:steps])
        native_top = native_logits[:steps].argmax(axis=1)
        ref_top = ref_logits[:steps].argmax(axis=1)
        disagree = [int(i) for i in numpy.nonzero(native_top != ref_top)[0]]
        margins = []
        for i in disagree:
            ordered = numpy.sort(ref_logits[i])[::-1]
            margins.append(round(float(ordered[0] - ordered[1]), 3))
        prefix = 0
        for a, b in zip(free["generated"], ref["greedy"]):
            if a != b:
                break
            prefix += 1
        rows.append({
            "case": name, "prompt_tokens": len(ref["prompt_ids"]),
            "chat_ids_equal": chat["prompt_ids"] == ref["prompt_ids"],
            "incremental_gap": forced["incremental"]["max_abs_logit_gap"],
            "incremental_same_top": forced["incremental"]["same_argmax"],
            "steps": steps, "max_abs": float(gap.max()), "mean_abs": float(gap.mean()),
            "step0_max_abs": float(gap[0].max()),
            "top1_agree": steps - len(disagree), "disagree_steps": disagree,
            "ref_margin_at_disagreement": margins,
            "free_greedy_prefix": prefix, "free_greedy_length": len(ref["greedy"]),
            "prefill_seconds": free["prefill_seconds"],
            "decode_tokens_per_second": free["decode_tokens_per_second"],
            "native_text": free["text"], "reference_text": ref["text"],
        })
    lines = ["| case | prompt tok | chat IDs equal | incremental gap | step 0 max abs | "
             "max abs | mean abs | top-1 agree | ref margin where not | free greedy prefix | "
             "prefill s | decode tok/s |",
             "|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|"]
    for r in rows:
        lines.append("| %s | %d | %s | %.4f | %.3f | %.3f | %.4f | %d/%d | %s | %d/%d | %.2f | %.1f |" % (
            r["case"], r["prompt_tokens"], "yes" if r["chat_ids_equal"] else "NO",
            r["incremental_gap"], r["step0_max_abs"], r["max_abs"], r["mean_abs"],
            r["top1_agree"], r["steps"], ", ".join(map(str, r["ref_margin_at_disagreement"])) or "-",
            r["free_greedy_prefix"], r["free_greedy_length"], r["prefill_seconds"],
            r["decode_tokens_per_second"]))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(reference, "native.md"), "w", encoding="utf-8") as handle:
        handle.write(text)
    with open(os.path.join(reference, "native.json"), "w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=1)
    print(text)


if __name__ == "__main__":
    main()
