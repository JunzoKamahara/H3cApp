#!/usr/bin/env python3
"""L1 of docs/plans/PROMPT_PLAN.ja.md: how far apart BF16 computations of the
same model already are, to judge h3_llm's distance from the reference by.

For each reference case (reference.py), the prompt plus its greedy tokens go
through transformers in one forward pass, giving the logits of every greedy
step at once (teacher forcing). Compared:
- generate vs one pass, both MPS BF16: transformers against itself (the
  incremental decode and the full pass add up in different orders);
- with --f32-device: MPS BF16 and h3_llm against an F32 pass, the closest
  thing to the exact value (h3_llm's logits come from native.json's run,
  read back from a fresh h3_llm --logits-out).

    PY=~/H3cApp-models/ph3-venv/bin/python
    $PY tools/prompt_l1/noise_floor.py --model-dir <folder> --reference <dir> \
        [--f32-device cpu --h3-llm <bin>]
"""
import argparse
import json
import os
import subprocess
import tempfile

import numpy


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--f32-device", default="")
    parser.add_argument("--h3-llm", default="")
    arguments = parser.parse_args()
    import torch
    from transformers import AutoModelForImageTextToText
    reference = os.path.expanduser(arguments.reference)
    names = sorted(f[:-5] for f in os.listdir(reference)
                   if f.endswith(".json") and not f.startswith("native"))

    def one_pass(device, dtype, ids, prompt_length, steps):
        model = models.get((device, dtype))
        if model is None:
            model = AutoModelForImageTextToText.from_pretrained(
                arguments.model_dir, dtype=dtype).to(device).eval()
            models[(device, dtype)] = model
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids], device=device)).logits[0]
        return out[prompt_length - 1: prompt_length - 1 + steps].float().cpu().numpy()

    models = {}
    lines = ["| case | steps | HF generate vs one pass (BF16): max / mean abs, top-1 | "
             "HF BF16 vs F32: max / mean abs, top-1 | h3_llm vs F32: max / mean abs, top-1 |",
             "|---|---:|---|---|---|"]
    for name in names:
        with open(os.path.join(reference, name + ".json"), encoding="utf-8") as handle:
            ref = json.load(handle)
        vocab = ref["vocab"]
        steps = len(ref["greedy"])
        generated = numpy.fromfile(os.path.join(reference, name + ".logits.f32"),
                                   dtype=numpy.float32).reshape(-1, vocab)[:steps]
        ids = ref["prompt_ids"] + ref["greedy"][:-1]
        bf16 = one_pass("mps", torch.bfloat16, ids, len(ref["prompt_ids"]), steps)

        def stats(a, b):
            gap = numpy.abs(a - b)
            agree = int((a.argmax(1) == b.argmax(1)).sum())
            return "%.3f / %.4f, %d/%d" % (gap.max(), gap.mean(), agree, len(a))

        cells = [stats(generated, bf16), "-", "-"]
        if arguments.f32_device:
            f32 = one_pass(arguments.f32_device, torch.float32, ids, len(ref["prompt_ids"]), steps)
            cells[1] = stats(generated, f32)
            if arguments.h3_llm:
                binary = os.path.abspath(os.path.expanduser(arguments.h3_llm))
                with tempfile.TemporaryDirectory() as scratch:
                    for file_name, values in (("p.txt", ref["prompt_ids"]), ("t.txt", ref["greedy"])):
                        with open(os.path.join(scratch, file_name), "w") as handle:
                            handle.write(" ".join(map(str, values)))
                    subprocess.run([binary, "--model", arguments.model_dir, "--capacity", "6144",
                                    "--ids", os.path.join(scratch, "p.txt"),
                                    "--teacher", os.path.join(scratch, "t.txt"),
                                    "--logits-out", os.path.join(scratch, "l.f32")],
                                   cwd=os.path.dirname(binary), check=True, capture_output=True)
                    native = numpy.fromfile(os.path.join(scratch, "l.f32"),
                                            dtype=numpy.float32).reshape(-1, vocab)[:steps]
                cells[2] = stats(native, f32)
        lines.append("| %s | %d | %s |" % (name, steps, " | ".join(cells)))
        print(lines[-1], flush=True)
    text = "\n".join(lines) + "\n"
    with open(os.path.join(reference, "noise_floor.md"), "w", encoding="utf-8") as handle:
        handle.write(text)


if __name__ == "__main__":
    main()
