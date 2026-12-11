#!/usr/bin/env python3
"""L1 of docs/plans/PROMPT_PLAN.ja.md: the reference that h3_llm is checked
against. For a few prompts, transformers (the same model folder, read only)
gives the chat-form token IDs, a greedy continuation and the logits of every
step of it.

    PY=~/H3cApp-models/ph3-venv/bin/python
    $PY tools/prompt_l1/reference.py --model-dir <Qwen3-VL-4B-Instruct> --name qwen3vl-4b \
        [--device mps --dtype bfloat16] [--new 64]

Writes under --out/<name>-<device>-<dtype>/: <case>.json (system and user
text, prompt IDs, greedy IDs) and <case>.logits.f32 (one row of F32 logits
per greedy step), and the system/user texts as files h3_llm can read.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "prompt_phase0"))
sys.path.insert(0, os.path.join(HERE, "..", "prompt_l0"))
import enhance  # noqa: E402
import local_write  # noqa: E402

DEFAULT_OUT = os.path.expanduser("~/H3cApp-models/prompt-l1/reference")


def cases():
    """(name, system, user): a bare chat, four phase 0 items with the short
    instruction, and one with the official guide (a long prompt)."""
    with open(os.path.join(HERE, "..", "prompt_phase0", "cases.json"), encoding="utf-8") as handle:
        by_id = {case["id"]: case for case in json.load(handle)["cases"]}
    short = enhance.system_text("short", enhance.DEFAULT_GUIDE) + local_write.JSON_RULE
    full = enhance.system_text("full", enhance.DEFAULT_GUIDE) + local_write.JSON_RULE
    picks = [("t03", "standard", short), ("t04", "minimal", short),
             ("t09", "creative", short), ("i06", "standard", short),
             ("t06", "creative", full)]
    yield ("hello", "You are a helpful assistant.",
           "日本の首都はどこですか？一文で答えてください。")
    for case_id, level, system in picks:
        name = "%s_%s_%s" % (case_id, level, "full" if system is full else "short")
        yield name, system, enhance.user_text(by_id[case_id], level)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--new", type=int, default=64)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--only", default="", help="case names, comma separated")
    arguments = parser.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    dtype = getattr(torch, arguments.dtype)
    tokenizer = AutoTokenizer.from_pretrained(arguments.model_dir)
    model = AutoModelForImageTextToText.from_pretrained(
        arguments.model_dir, dtype=dtype).to(arguments.device).eval()
    folder = os.path.join(arguments.out, "%s-%s-%s" % (arguments.name, arguments.device, arguments.dtype))
    os.makedirs(folder, exist_ok=True)
    wanted = set(filter(None, arguments.only.split(",")))
    for name, system, user in cases():
        if wanted and name not in wanted:
            continue
        for part, text in (("system", system), ("user", user)):
            with open(os.path.join(folder, "%s.%s.txt" % (name, part)), "w", encoding="utf-8") as handle:
                handle.write(text)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                            return_tensors="pt", return_dict=True)["input_ids"]
        began = time.time()
        with torch.no_grad():
            out = model.generate(input_ids=ids.to(arguments.device),
                                 attention_mask=torch.ones_like(ids).to(arguments.device),
                                 do_sample=False, max_new_tokens=arguments.new,
                                 output_logits=True, return_dict_in_generate=True,
                                 eos_token_id=[151645, 151643], pad_token_id=151643)
        seconds = time.time() - began
        greedy = out.sequences[0, ids.shape[1]:].tolist()
        logits = torch.stack([step[0].float().cpu() for step in out.logits])
        logits.numpy().astype("float32").tofile(os.path.join(folder, name + ".logits.f32"))
        record = {"name": name, "model": arguments.name, "device": arguments.device,
                  "dtype": arguments.dtype, "prompt_ids": ids[0].tolist(), "greedy": greedy,
                  "vocab": int(logits.shape[1]), "seconds": round(seconds, 2),
                  "text": tokenizer.decode(greedy, skip_special_tokens=True)}
        with open(os.path.join(folder, name + ".json"), "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=1)
        print("%s: %d prompt tokens, %d greedy in %.1f s" % (name, ids.shape[1], len(greedy), seconds), flush=True)


if __name__ == "__main__":
    main()
