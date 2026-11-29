#!/usr/bin/env python3
"""Q0b: what a small model writes when it is asked to help with a prompt -
the other use the same weights would have (the prompt helper). A quick
look, not a benchmark: seven fixed tasks, greedy decoding, one model per
run, through transformers.

    lang.py --model <folder> --name <label> [--device mps] [--tokens 320]

Writes $Q0_OUT/lang/<label>.json: per task the answer, the seconds and the
tokens written.
"""
import argparse
import json
import os
import time

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

OUT = os.environ.get("Q0_OUT", os.path.expanduser("~/H3cApp-models/qwen35/q0"))
WRITER = ("You write prompts for a text-to-video model. Rewrite the user's request as one English "
          "paragraph of 60 to 100 words that describes the shot: subject, action, setting, camera, "
          "light and sound. Keep every detail the user gave and add none that contradicts it. "
          "Spoken lines stay in their original language, exactly as given, inside "
          "<d>[Language] ...</d>. Output only the paragraph.")
TASKS = [
    ("ja_to_en", WRITER, "雨上がりの路地を、赤い傘をさした女性がゆっくり歩いていく。カメラは後ろから追いかける。", []),
    ("short", WRITER, "A cat playing with a ball of yarn.", []),
    ("keep_details", WRITER, "夕方の漁港。青い帽子の老人が左から右へ歩く。手には黄色いバケツ。"
                             "背景に白い船が3隻。カメラは固定。音楽は無し。", []),
    ("keep_line", WRITER, "台所でおばあさんが味噌汁をお椀によそって、こちらを向いて"
                          "「熱いから気をつけてね」と言う。", []),
    ("json", "Answer with one JSON object and nothing else. Keys: \"prompt\" (the user's request as an "
             "English description of the shot, under 60 words), \"seconds\" (integer length of the clip), "
             "\"has_dialogue\" (true or false), \"line\" (the spoken line exactly as given, or null).",
     "5秒の動画。台所でおばあさんが味噌汁をよそって「熱いから気をつけてね」と言う。", []),
    ("kana", "次の台詞を、読みのとおりに、ひらがなだけで書き直してください。1 行に 1 つ、ほかの説明は書かない。",
     "熱いから気をつけてね\n今年の桜は遅いね\n終電は十二時ですよ\n明日の朝、駅で待っています", []),
    ("picture", "You describe reference pictures for a video prompt.",
     "Describe the person in Picture 1 and the person in Picture 2 in one English sentence each "
     "(age, clothing, setting). Start the sentences with \"Picture 1:\" and \"Picture 2:\".",
     ["fisher.png", "grandmother.png"]),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--tokens", type=int, default=320)
    parser.add_argument("--only")
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.model)
    started = time.time()
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16)
    model.to(args.device).eval()
    loaded = time.time() - started
    results = {"model": os.path.basename(args.model.rstrip("/")), "load_seconds": round(loaded, 1), "tasks": {}}
    for name, system, user, pictures in TASKS:
        if args.only and name not in args.only.split(","):
            continue
        content = [{"type": "image", "path": os.path.join(OUT, "inputs", picture)} for picture in pictures]
        content.append({"type": "text", "text": user})
        messages = [{"role": "system", "content": [{"type": "text", "text": system}]},
                    {"role": "user", "content": content}]
        try:
            inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                   return_dict=True, return_tensors="pt", enable_thinking=False)
        except TypeError:
            inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                   return_dict=True, return_tensors="pt")
        inputs = inputs.to(args.device)
        started = time.time()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.tokens, do_sample=False)
        written = out[0][inputs["input_ids"].shape[1]:]
        answer = processor.decode(written, skip_special_tokens=True).strip()
        seconds = time.time() - started
        results["tasks"][name] = {"answer": answer, "seconds": round(seconds, 1), "tokens": int(len(written)),
                                  "input_tokens": int(inputs["input_ids"].shape[1])}
        print("== %s (%d tokens in %.1f s)\n%s\n" % (name, len(written), seconds, answer), flush=True)
    os.makedirs(os.path.join(OUT, "lang"), exist_ok=True)
    json.dump(results, open(os.path.join(OUT, "lang", args.name + ".json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
