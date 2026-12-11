#!/usr/bin/env python3
"""The helper app's image and translate-only instructions, measured with the
native worker and a shared model (docs/plans/PROMPT_PLAN.ja.md, A.12).

    python3 tools/prompt_h1/template_eval.py --worker <h3_llm_worker> \
        --model-dir <Qwen3-VL-4B-Instruct> --version v2 [--tasks image,translate]

The 20 phase 0 requests are written as images (minimal, standard,
creative: 60) and translated (20), with the instruction files of
tools/prompt_h1/templates/<version>/, put together as the app does
(StudioCore/Templates.swift: the file, then the reply rule) and checked as
the app checks (StudioCore/Checks.swift), before and after the app's quote
cleanup. Fixed seeds per item, so versions are compared on the same draws.
Records and a summary go under --out/<version>/.
"""
import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "prompt_l2"))
from worker_run import Worker  # noqa: E402

DEFAULT_OUT = os.path.expanduser("~/H3cApp-models/prompt-h1/templates")
CJK = re.compile(r"[぀-ヿ㐀-鿿＀-￯]")
QUOTED = re.compile(r"「([^」]+)」|“([^”]+)”|\"([^\"]+)\"")
RATIOS = ["1:1", "5:4", "4:3", "3:2", "16:9", "21:9", "4:5", "3:4", "2:3", "9:16"]
IMAGE_KEYS = ["expanded_caption", "aspect_ratio", "summary_ja"]
TRANSLATION_KEYS = ["english", "summary_ja"]


def reply_rule(keys):
    """Templates.jsonRule in Swift."""
    quoted = ['"%s"' % k for k in keys]
    listed = ", ".join(quoted) if len(keys) == 4 else (
        ", ".join(quoted[:-1]) + " and " + quoted[-1] if len(quoted) > 1 else quoted[0])
    count = ["zero", "one", "two", "three", "four", "five"][min(len(keys), 5)]
    return ("\n## How to reply\n\nReply with one JSON object and nothing else: no Markdown fence, "
            "no text before or after it. It has exactly these %s keys, each a string: %s.\n" % (count, listed))


def spans(text):
    return [next(g for g in m.groups() if g) for m in QUOTED.finditer(text)]


def parse(text, keys):
    body = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", body, re.S)
    if fenced:
        body = fenced.group(1)
    try:
        fields = json.loads(body)
    except ValueError:
        return None
    if not isinstance(fields, dict) or set(fields) != set(keys) or \
            not all(isinstance(fields[k], str) for k in keys):
        return None
    return fields


def clean_quotes(text, quoted, target='"%s"'):
    """The app's cleanup: the exact quoted text in single, curly or Japanese
    quotes becomes straight double quotes (image) or 「」 (translation)."""
    for span in quoted:
        for left, right in (("'", "'"), ("‘", "’"), ("“", "”"), ("「", "」"), ('"', '"')):
            text = text.replace(left + span + right, target % span)
    return text


def check_image(fields, quoted):
    failed = []
    caption = fields["expanded_caption"]
    if not caption.strip():
        failed.append("caption_empty")
    if fields["aspect_ratio"].strip() not in RATIOS:
        failed.append("aspect_ratio_unknown")
    if any('"%s"' % s not in caption for s in quoted):
        failed.append("quoted_text_not_verbatim")
    if CJK.search(re.sub(r'"[^"\n]*"', "", caption)):
        failed.append("not_english_outside_quotes")
    if not CJK.search(fields["summary_ja"]):
        failed.append("summary_not_japanese")
    return failed


def check_translation(fields, quoted):
    failed = []
    english = fields["english"]
    if not english.strip():
        failed.append("translation_empty")
    if any(s not in english for s in quoted):
        failed.append("quoted_text_not_verbatim")
    if CJK.search(re.sub(r'「[^」]*」|"[^"\n]*"', "", english)):
        failed.append("not_english_outside_quotes")
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--worker", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--tasks", default="image,translate")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=20261201)
    arguments = parser.parse_args()
    folder = os.path.join(HERE, "templates", arguments.version)
    with open(os.path.join(HERE, "..", "prompt_phase0", "cases.json"), encoding="utf-8") as handle:
        cases = json.load(handle)["cases"]
    out = os.path.join(arguments.out, arguments.version)
    os.makedirs(out, exist_ok=True)
    worker = Worker(os.path.abspath(os.path.expanduser(arguments.worker)), arguments.model_dir, 4096)
    jobs = []
    if "image" in arguments.tasks:
        system = open(os.path.join(folder, "image_instruction.md"), encoding="utf-8").read() + reply_rule(IMAGE_KEYS)
        for case in cases:
            for level in ("minimal", "standard", "creative"):
                jobs.append(("image", case, level, system,
                             "level: %s\n\nThe user's text:\n%s" % (level, case["prompt"])))
    if "translate" in arguments.tasks:
        system = open(os.path.join(folder, "translate_instruction.md"), encoding="utf-8").read() + reply_rule(TRANSLATION_KEYS)
        for case in cases:
            jobs.append(("translate", case, "translate", system, "The user's text:\n%s" % case["prompt"]))
    summary = {}
    for index, (task, case, level, system, user) in enumerate(jobs, 1):
        request_id = "%s_%s_%s" % (task, case["id"], level)
        worker.send({"type": "generate", "id": request_id, "system": system, "user": user,
                     "max_new": 1024, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                     "seed": arguments.seed + 10 * index})
        result, _ = worker.until("result", request_id)
        quoted = spans(case["prompt"])
        keys = IMAGE_KEYS if task == "image" else TRANSLATION_KEYS
        fields = parse(result.get("text", ""), keys) if result["event"] == "result" else None
        record = {"task": task, "case": case["id"], "level": level, "quoted": quoted,
                  "text": result.get("text"), "stop": result.get("stop"), "tokens": result.get("tokens")}
        if fields is None:
            record["failed"] = ["no_json"]
            record["failed_after_cleanup"] = ["no_json"]
        else:
            record["fields"] = fields
            check = check_image if task == "image" else check_translation
            record["failed"] = check(fields, quoted)
            cleaned = dict(fields)
            key = "expanded_caption" if task == "image" else "english"
            cleaned[key] = clean_quotes(fields[key], quoted, '"%s"' if task == "image" else "「%s」")
            record["failed_after_cleanup"] = check(cleaned, quoted)
        with open(os.path.join(out, request_id + ".json"), "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=1)
        row = summary.setdefault(task, {"items": 0, "pass": 0, "pass_after_cleanup": 0, "no_json": 0,
                                        "with_quotes": 0, "quotes_kept": 0, "failures": {}})
        row["items"] += 1
        row["pass"] += not record["failed"]
        row["pass_after_cleanup"] += not record["failed_after_cleanup"]
        row["no_json"] += record["failed"] == ["no_json"]
        if quoted:
            row["with_quotes"] += 1
            row["quotes_kept"] += "quoted_text_not_verbatim" not in record["failed_after_cleanup"] and fields is not None
        for name in record["failed_after_cleanup"]:
            row["failures"][name] = row["failures"].get(name, 0) + 1
        print("%s %-34s %s" % (time.strftime("%H:%M:%S"), request_id,
                               ",".join(record["failed"]) or "ok"), flush=True)
    summary["exit"] = worker.close()
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
