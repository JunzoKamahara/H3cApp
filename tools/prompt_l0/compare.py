#!/usr/bin/env python3
"""R1 of docs/plans/PROMPT_PLAN.ja.md 12.4: the phase 0 checks, and a few more,
over every writer's texts side by side (the Claude API's from phase 0 and
the local models' from local_write.py).

    python3 tools/prompt_l0/compare.py [--out <file.md>]

Columns:
- pass: every phase 0 check passes on the strings as written.
- pass after the app's cleanup: the same once a leading alignment line,
  which the app writes itself (enhance.alignment_line), is taken off the
  description. Only that exact fixed line is removed.
- added dialogue: a spoken line (<d>...</d>) in a case whose request has none.
- lost counts (t09): the description no longer says three blue and one yellow.
- no JSON: no usable answer even after the one repair.
Standard library only.
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "prompt_phase0"))
import enhance  # noqa: E402

SOURCES = [("claude-opus-5-5", os.path.expanduser("~/H3cApp-models/prompt-p0/text"))]
LOCAL = os.path.expanduser("~/H3cApp-models/prompt-l0/text")


def strip_alignment(case, fields):
    description = fields["integrated_multimodal_description"].strip()
    shots = max(1, len(enhance.SHOT.findall(description)))
    line = enhance.alignment_line(case["mode"], shots, float(case["seconds"]))
    if line and description.startswith(line):
        fields = dict(fields)
        fields["integrated_multimodal_description"] = description[len(line):].strip()
    return fields


def counts_kept(text):
    text = text.lower()
    return bool(re.search(r"\b(three|3)\s+blue", text) and re.search(r"\b(one|1|a single)\s+yellow", text))


def records(folder):
    for name in sorted(os.listdir(folder)):
        if name.endswith(".json"):
            with open(os.path.join(folder, name), encoding="utf-8") as handle:
                yield json.load(handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default=os.path.join(LOCAL, "compare.md"))
    arguments = parser.parse_args()
    writers = list(SOURCES) + [(name, os.path.join(LOCAL, name)) for name in sorted(os.listdir(LOCAL))
                               if os.path.isdir(os.path.join(LOCAL, name))]
    lines = ["| writer | instruction | items | no JSON | pass | pass after the app's cleanup | "
             "added dialogue | t09 counts kept | chars (mean) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, root in writers:
        for variant in ("full", "short"):
            folder = os.path.join(root, variant)
            if not os.path.isdir(folder):
                continue
            rows = list(records(folder))
            good = [r for r in rows if "fields" in r]
            cleaned = []
            for r in good:
                fields = strip_alignment(r["case"], r["fields"])
                cleaned.append((r, fields, enhance.check(r["case"], r["level"], fields)))
            added = sum(1 for r, f, _ in cleaned if not r["case"].get("dialogue")
                        and enhance.SPOKEN.search(" ".join(f[k] for k in enhance.FIELDS)))
            t09 = [r for r in good if r["case"]["id"] == "t09"]
            lines.append("| %s | %s | %d | %d | %d | %d | %d | %d/%d | %d |" % (
                name, variant, len(rows), len(rows) - len(good),
                sum(1 for r in good if not r["failed_checks"]),
                sum(1 for _, _, failed in cleaned if not failed), added,
                sum(1 for r in t09 if counts_kept(r["fields"]["integrated_multimodal_description"])), len(t09),
                sum(len(r["prompt"]) for r in good) / max(1, len(good))))
    text = "\n".join(lines) + "\n"
    with open(arguments.out, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
