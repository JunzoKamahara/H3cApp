#!/usr/bin/env python3
"""The clip-plan instruction, measured with the native worker
(docs/plans/PROMPT_PLAN.ja.md A.15): what goes in front of every clip.

    python3 tools/prompt_h3/plan_eval.py --worker <h3_llm_worker> \
        --model-dir <Qwen3-VL-4B-Instruct> --version v2

Eight stories (none from phase 0's cases) are planned twice each with fixed
seeds, with tools/prompt_h3/templates/<version>/clip_plan_instruction.md and
the reply rule the app adds (v1: the writer's common_prompt; v2: no
common_prompt, the app joins style and characters). For each plan: whether
the common text holds action or camera words, words of the story's places,
and the app's other plan warnings. Records and a summary go under --out.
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

DEFAULT_OUT = os.path.expanduser("~/H3cApp-models/prompt-h3/plan-eval")
STORIES = [
    ("warrior", 13, "豹頭の戦士が霧の森で目を覚まし、ゆっくり立ち上がる。そのまま森の奥へ歩き出す。場面が変わり、古い石の廃墟の入口に戦士が立つ。"),
    ("station", 12, "雨の夜、駅のホームで少女が電車を待っている。電車が来て乗り込む。車内で窓の外を見つめる。"),
    ("kitchen", 12, "祖母が台所で味噌汁をよそいながら「熱いから気をつけてね」と言う。孫がお椀を受け取り、食卓で飲む。"),
    ("cafe", 10, "古い喫茶店「珈琲 月光」の前を黒い猫が歩いている。店主がドアを開けて、猫に餌をやる。"),
    ("moon", 12, "宇宙飛行士が月面を歩き、旗を立てる。振り返って、空に浮かぶ地球を見上げる。"),
    ("kite", 10, "夕暮れの海辺で少年が凧を揚げる。凧が高く上がり、少年が笑いながら走って追いかける。"),
    ("samurai", 14, "侍が竹林で刀を抜いて構える。風が吹き、竹の葉が舞う。場面が変わり、侍が城の門をくぐる。"),
    ("robot", 12, "小さなロボットが工場で箱を運び、棚に置く。夜になり、ロボットが窓から星を見る。"),
]
# What each story says about who appears, which the common text must keep
# (A.15: v3 turned the leopard-headed warrior into a man): one pattern per
# person or creature, all of them needed.
TRAITS = {
    "warrior": [r"leopard"],
    "station": [r"\bgirl\b"],
    "kitchen": [r"grand(mother|ma)|elderly woman|old woman", r"grand(child|son|daughter)|\bchild\b|\bboy\b|\bgirl\b"],
    "cafe": [r"black cat", r"owner|shopkeeper|master|barista|\bman\b|\bwoman\b"],
    "moon": [r"astronaut"],
    "kite": [r"\bboy\b"],
    "samurai": [r"samurai"],
    "robot": [r"(small|little|tiny|compact)\b[^.]*robot|robot[^.]*\b(small|little|tiny|compact)"],
}
ACTION = re.compile(r"\b(stand|stands|standing|stood|walk|walks|walking|run|runs|running|sit|sits|sitting|"
                    r"move|moves|moving|movement|look|looks|looking|hold|holds|holding|rise|rises|rising|wake|"
                    r"wakes|waking|turn|turns|turning|enter|enters|entering|open|opens|wait|waits|waiting|"
                    r"carry|carries|drink|drinks|say|says|speak|speaks|pans|panning|zoom|zooms|tracking|cut|"
                    r"still|motionless|faces|facing|gazes|gazing|watches|watching)\b", re.I)
CJK = re.compile(r"[぀-ヿ㐀-鿿＀-￯]")
QUOTED = re.compile(r"「([^」]+)」|“([^”]+)”|\"([^\"]+)\"")
STOP = {"with", "from", "into", "that", "this", "their", "there", "where", "which", "while", "under", "over",
        "the", "and", "of", "a", "an", "in", "on", "at", "to", "its", "old", "dark", "small", "large", "night",
        "evening", "light", "soft", "gray", "grey", "blue", "green", "greens", "brown", "browns", "golden", "gold",
        "white", "black", "warm", "cool", "tones", "colors", "muted", "amber", "sepia", "silver", "bright"}


def reply_rule(version):
    if version == "v1":
        return ('\n## How to reply\n\nReply with one JSON object and nothing else: no Markdown fence, no text '
                'before or after it. It has exactly these seven keys: "style", "characters", "setting", "sound", '
                '"common_prompt" and "summary_ja", each a string, and "clips", a list of objects with the keys '
                '"title", "seconds", "connection" and "prompt".\n')
    if version == "v8":
        return ('\n## How to reply\n\nReply with one JSON object and nothing else: no Markdown fence, no text '
                'before or after it. It has exactly these six keys: "style", "setting", "sound" and "summary_ja", '
                'each a string; "characters", a list of objects with the keys "name" and "looks"; and "clips", a '
                'list of objects with the keys "title", "seconds", "connection", "characters" (a list of names) '
                'and "prompt".\n')
    return ('\n## How to reply\n\nReply with one JSON object and nothing else: no Markdown fence, no text '
            'before or after it. It has exactly these six keys: "style", "characters", "setting", "sound" and '
            '"summary_ja", each a string, and "clips", a list of objects with the keys "title", "seconds", '
            '"connection" and "prompt".\n')


def keys(version):
    base = ["style", "characters", "setting", "sound", "clips", "summary_ja"]
    return base + ["common_prompt"] if version == "v1" else base


def sentence(text):
    """A sentence as the app writes it: capital first, a full stop last,
    no "wearing none"."""
    text = re.sub(r",?\s*wearing none\b", "", text.strip())
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    return text if text[-1] in ".!?" else text + "."


def text_of(value):
    """A field the 4B sometimes returns as a list of sentences."""
    return " ".join(map(str, value)) if isinstance(value, list) else str(value)


def assemble(plan):
    """ClipPlanner.assembleCommon in Swift: style, then the characters."""
    plan = dict(plan, style=text_of(plan["style"]), characters=text_of(plan["characters"]))
    parts = [sentence(plan["style"])]
    if plan["characters"].strip().lower().rstrip(".") not in ("none", ""):
        parts.append(sentence(plan["characters"]))
    return " ".join(p for p in parts if p)


def frames(seconds):
    return 5 + 17 * -(-(24 * seconds - 5) // 17)


def total_seconds(clips):
    total = 0
    for index, clip in enumerate(clips):
        total += frames(clip["seconds"])
        if index > 0 and clip.get("connection") != "cut":
            total -= 22
    return total / 24


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--worker", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--seeds", default="20261201,20261202")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--rescore", action="store_true", help="score the saved replies again, no worker")
    arguments = parser.parse_args()
    system = open(os.path.join(HERE, "templates", arguments.version, "clip_plan_instruction.md"),
                  encoding="utf-8").read() + reply_rule(arguments.version)
    out = os.path.join(arguments.out, arguments.version)
    os.makedirs(out, exist_ok=True)
    worker = None if arguments.rescore else Worker(os.path.abspath(os.path.expanduser(arguments.worker)),
                                                   arguments.model_dir, 4096)
    summary = {"plans": 0, "no_json": 0, "action_in_common": 0, "place_in_common": 0, "traits_lost": 0,
               "warnings": {}}
    for name, target, story in STORIES:
        for seed in map(int, arguments.seeds.split(",")):
            request_id = "%s_%d" % (name, seed)
            if worker is None:
                saved = json.load(open(os.path.join(out, request_id + ".json"), encoding="utf-8"))
                result = {"text": saved["text"], "tokens": saved.get("tokens")}
            else:
                worker.send({"type": "generate", "id": request_id, "system": system,
                             "user": "target length: %d seconds\n\nThe user's story:\n%s" % (target, story),
                             "max_new": 1536, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": seed})
                result, _ = worker.until("result", request_id)
            text = result.get("text", "").strip()
            fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
            try:
                plan = json.loads(fenced.group(1) if fenced else text)
                ok = isinstance(plan, dict) and set(plan) == set(keys(arguments.version)) and \
                    isinstance(plan.get("clips"), list) and plan["clips"]
            except ValueError:
                plan, ok = None, False
            record = {"story": name, "seed": seed, "text": text, "tokens": result.get("tokens")}
            summary["plans"] += 1
            if not ok:
                summary["no_json"] += 1
                record["failed"] = ["no_json"]
            else:
                common = plan["common_prompt"] if arguments.version == "v1" else assemble(plan)
                place_words = {w for w in re.findall(r"[a-z]{4,}", text_of(plan["setting"]).lower()) if w not in STOP}
                failed = []
                actions = sorted(set(m.lower() for m in ACTION.findall(common)))
                places = sorted(w for w in place_words if re.search(r"\b%s\b" % w, common.lower()))
                if actions:
                    failed.append("action_in_common")
                    summary["action_in_common"] += 1
                if places:
                    failed.append("place_in_common")
                    summary["place_in_common"] += 1
                lost = [t for t in TRAITS[name] if not re.search(t, common, re.I)]
                if lost:
                    failed.append("traits_lost")
                    summary["traits_lost"] += 1
                clips = [c for c in plan["clips"] if isinstance(c, dict)]
                for c in clips:
                    c["seconds"] = min(max(int(c.get("seconds", 5) or 5), 3), 15)
                if not 2 <= len(clips) <= 6:
                    failed.append("clip_count")
                if abs(total_seconds(clips) - target) > max(3, target * 0.3):
                    failed.append("length_off_target")
                every = common + "\n" + "\n".join(str(c.get("prompt", "")) for c in clips)
                prose = re.sub(r"<d>.*?</d>|\"[^\"\n]*\"", "", every, flags=re.S)
                if CJK.search(prose):
                    failed.append("not_english_outside_quotes")
                if any(next(g for g in m.groups() if g) not in every for m in QUOTED.finditer(story)):
                    failed.append("quoted_text_not_verbatim")
                for item in failed:
                    if item not in ("action_in_common", "place_in_common", "traits_lost"):
                        summary["warnings"][item] = summary["warnings"].get(item, 0) + 1
                record.update({"common": common, "actions": actions, "places": places, "failed": failed,
                               "clips": [(c.get("seconds"), c.get("connection")) for c in clips]})
            with open(os.path.join(out, request_id + ".json"), "w", encoding="utf-8") as handle:
                json.dump(record, handle, ensure_ascii=False, indent=1)
            print("%s %-18s %s | %s" % (time.strftime("%H:%M:%S"), request_id, ",".join(record["failed"]) or "ok",
                                         record.get("common", "")[:110]), flush=True)
    if worker is not None:
        summary["exit"] = worker.close()
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
