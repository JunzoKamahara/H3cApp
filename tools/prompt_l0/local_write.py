#!/usr/bin/env python3
"""L0 of docs/plans/PROMPT_PLAN.ja.md (R1 of 12.4): the light text encoders' own
Qwen3-VL-4B and 2B write the phase 0 cases, as plain LLMs, through
transformers (the reference environment, not what the app will ship).

    PY=~/H3cApp-models/ph3-venv/bin/python
    $PY tools/prompt_l0/local_write.py write --model-dir <...>/Qwen3-VL-4B-Instruct --name qwen3vl-4b
    $PY tools/prompt_l0/local_write.py report

The model folder is only read: the weights as the app keeps them, the
tokenizer and the chat template in tokenizer_config.json. The sampling
defaults come from the publisher's generation_config.json at the same
revision, kept apart under --aux (the app does not download it). No H3 key,
projection or LoRA is loaded. The instruction, the user text, the way the
four strings are put together and the checks are phase 0's (enhance.py), so
the results sit next to the Claude API's in ~/H3cApp-models/prompt-p0/text.

A model that returns no JSON object, or one without the four strings, is
asked once to repair it (the plan's "one repair"). Results go under --out.
"""
import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "prompt_phase0"))
import enhance  # noqa: E402  (phase 0's instruction, assembly and checks)

DEFAULT_OUT = os.path.expanduser("~/H3cApp-models/prompt-l0/text")
DEFAULT_AUX = os.path.expanduser("~/H3cApp-models/prompt-l0/aux")
KEYS = ("integrated_multimodal_description", "overall_soundscape",
        "non_diegetic_music", "summary_ja")

JSON_RULE = """
## How to reply

Reply with one JSON object and nothing else: no Markdown fence, no text before or after it. It has exactly these four keys, each a string: "integrated_multimodal_description", "overall_soundscape", "non_diegetic_music", "summary_ja".
"""

REPAIR = ("Your reply was not a JSON object with exactly the four string keys "
          "integrated_multimodal_description, overall_soundscape, "
          "non_diegetic_music and summary_ja. Reply again with that JSON "
          "object only.")


def parse(text):
    """The JSON object in a reply, or None. A Markdown fence around it is
    taken off; anything else around it counts as a format failure."""
    body = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", body, re.S)
    if fenced:
        body = fenced.group(1)
    try:
        fields = json.loads(body)
    except ValueError:
        return None, "not_json"
    if not isinstance(fields, dict) or set(fields) != set(KEYS) \
            or not all(isinstance(fields[k], str) for k in KEYS):
        return None, "wrong_keys"
    return fields, ("fenced" if fenced else None)


class Writer:
    def __init__(self, model_dir, aux_dir, device):
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        self.torch = torch
        config = json.load(open(os.path.join(model_dir, "config.json")))
        provenance = json.load(open(os.path.join(
            model_dir, "H3_TEXT_ENCODER_PROVENANCE.json")))
        self.revision = provenance.get("revision")
        self.repo = provenance.get("repo")
        generation = json.load(open(os.path.join(
            aux_dir, os.path.basename(model_dir.rstrip("/")), self.revision,
            "generation_config.json")))
        self.sampling = {k: generation[k] for k in ("temperature", "top_p", "top_k")}
        self.eos = generation["eos_token_id"]
        began = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_dir, dtype=torch.bfloat16).to(device).eval()
        self.device = device
        self.load_seconds = round(time.time() - began, 1)
        self.layers = config["text_config"]["num_hidden_layers"]

    def reply(self, messages, seed, max_new_tokens):
        torch = self.torch
        ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt",
            return_dict=True)["input_ids"].to(self.device)
        torch.manual_seed(seed)
        began = time.time()
        with torch.no_grad():
            out = self.model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids),
                do_sample=True, max_new_tokens=max_new_tokens,
                eos_token_id=self.eos, pad_token_id=self.eos[-1], **self.sampling)
        if self.device == "mps":
            torch.mps.synchronize()
        seconds = time.time() - began
        new = out[0, ids.shape[1]:]
        text = self.tokenizer.decode(new, skip_special_tokens=True)
        finished = bool(len(new) and int(new[-1]) in self.eos)
        return text, {"input_tokens": int(ids.shape[1]),
                      "output_tokens": int(len(new)),
                      "seconds": round(seconds, 1), "finished": finished}


def write_one(writer, case, level, variant, system, arguments, seed):
    folder = os.path.join(arguments.out, arguments.name, variant)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "%s_%s.json" % (case["id"], level))
    if os.path.exists(path) and not arguments.redo:
        return path, "kept"
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": enhance.user_text(case, level)}]
    text, usage = writer.reply(messages, seed, arguments.max_new_tokens)
    fields, note = parse(text)
    attempts = [{"text": text, "usage": usage, "parse": note}]
    if fields is None:
        messages += [{"role": "assistant", "content": text},
                     {"role": "user", "content": REPAIR}]
        text, usage = writer.reply(messages, seed + 1, arguments.max_new_tokens)
        fields, note = parse(text)
        attempts.append({"text": text, "usage": usage, "parse": note})
    record = {
        "case": case, "level": level, "variant": variant,
        "model": arguments.name, "repo": writer.repo, "revision": writer.revision,
        "dtype": "bfloat16", "device": writer.device, "seed": seed,
        "sampling": writer.sampling, "attempts": attempts,
        "json_first_try": attempts[0]["parse"] in (None, "fenced"),
        "repaired": len(attempts) > 1 and fields is not None,
        "seconds_taken": round(sum(a["usage"]["seconds"] for a in attempts), 1),
        "usage": {"input_tokens": sum(a["usage"]["input_tokens"] for a in attempts),
                  "output_tokens": sum(a["usage"]["output_tokens"] for a in attempts)},
    }
    if fields is None:
        record["error"] = {"type": "bad_output", "parse": attempts[-1]["parse"]}
    else:
        record["fields"] = fields
        record["prompt"] = enhance.assemble(case, fields)
        record["failed_checks"] = enhance.check(case, level, fields)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2)
    return path, "error" if "error" in record else (
        "ok" if not record["failed_checks"] else "fail " + ",".join(record["failed_checks"]))


def command_write(arguments):
    device = "mps" if arguments.device == "mps" else "cpu"
    writer = Writer(arguments.model_dir, arguments.aux, device)
    print("loaded %s (%s, %d layers) in %.1f s" % (
        arguments.name, writer.revision[:8], writer.layers, writer.load_seconds), flush=True)
    cases = enhance.load_cases(arguments)
    if arguments.modes:
        cases = [c for c in cases if c["mode"] in arguments.modes.split(",")]
    index = 0
    for variant in arguments.variants.split(","):
        system = enhance.system_text(variant, arguments.guide) + JSON_RULE
        for case in cases:
            for level in arguments.levels.split(","):
                index += 1
                path, outcome = write_one(writer, case, level, variant, system,
                                          arguments, arguments.seed + 10 * index)
                print("%s %-40s %s" % (time.strftime("%H:%M:%S"),
                                       os.path.relpath(path, arguments.out), outcome), flush=True)


def command_report(arguments):
    lines = ["| model | variant | level | written | no JSON after repair | JSON first try | "
             "all checks pass | failed checks (count) | prompt chars (mean) | "
             "seconds (mean) | out tok (mean) | tok/s (mean) |",
             "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|"]
    for name in sorted(os.listdir(arguments.out)):
        for variant in ("full", "short"):
            folder = os.path.join(arguments.out, name, variant)
            if not os.path.isdir(folder):
                continue
            records = [json.load(open(os.path.join(folder, f), encoding="utf-8"))
                       for f in sorted(os.listdir(folder)) if f.endswith(".json")]
            for level in enhance.LEVELS:
                rows = [r for r in records if r["level"] == level]
                if not rows:
                    continue
                good = [r for r in rows if "error" not in r]
                counts = {}
                for r in good:
                    for c in r["failed_checks"]:
                        counts[c] = counts.get(c, 0) + 1
                rates = [a["usage"]["output_tokens"] / a["usage"]["seconds"]
                         for r in rows for a in r["attempts"] if a["usage"]["seconds"]]
                lines.append("| %s | %s | %s | %d | %d | %d | %d | %s | %d | %.1f | %d | %.1f |" % (
                    name, variant, level, len(rows), len(rows) - len(good),
                    sum(1 for r in rows if r["json_first_try"]),
                    sum(1 for r in good if not r["failed_checks"]),
                    ", ".join("%s (%d)" % kv for kv in sorted(counts.items())) or "-",
                    sum(len(r["prompt"]) for r in good) / max(1, len(good)),
                    sum(r["seconds_taken"] for r in rows) / len(rows),
                    sum(r["usage"]["output_tokens"] for r in rows) / len(rows),
                    sum(rates) / max(1, len(rates))))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(arguments.out, "report.md"), "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("write", "report"))
    parser.add_argument("--model-dir", help="a model folder as the app keeps it")
    parser.add_argument("--name", help="the name of this writer in the results")
    parser.add_argument("--aux", default=DEFAULT_AUX)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--guide", default=enhance.DEFAULT_GUIDE)
    parser.add_argument("--variants", default="full,short")
    parser.add_argument("--levels", default=",".join(enhance.LEVELS))
    parser.add_argument("--modes", default="")
    parser.add_argument("--cases", default="")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--redo", action="store_true")
    arguments = parser.parse_args()
    if arguments.command == "write":
        if not (arguments.model_dir and arguments.name):
            parser.error("write needs --model-dir and --name")
        command_write(arguments)
    else:
        command_report(arguments)


if __name__ == "__main__":
    main()
