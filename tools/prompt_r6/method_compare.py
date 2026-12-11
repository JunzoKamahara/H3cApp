#!/usr/bin/env python3
"""A.26 of docs/plans/PROMPT_PLAN.ja.md: R6's stories with the Ryko way (A.25) against the official way (v8).

The official plans are A.24's (~/H3cApp-models/prompt-r6/v8/plans). This
writes the same stories with the same writers and plan seeds, by the clip-plan
instruction v8 followed by the app's clip_plan_ryko.md (ClipPlanner.rykoTemplate),
and compares the two ways in text.

    python3 tools/prompt_r6/method_compare.py write --writer claude
    python3 tools/prompt_r6/method_compare.py write --writer 4b   # the native worker; takes the GPU lock
    python3 tools/prompt_r6/method_compare.py write --writer 2b
    python3 tools/prompt_r6/method_compare.py compare             # table and ryko2/compare.json
    python3 tools/prompt_r6/method_compare.py run --writer claude # cut frames and joined videos, as A.24

Output goes to ~/H3cApp-models/prompt-r6/ryko2/ (not into Git). Standard library only.
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cast_compare as v8  # noqa: E402  (sets clip_compare up for v8)

cc = v8.cc
plan_eval = v8.plan_eval
OFFICIAL_BASE = cc.BASE                      # .../prompt-r6/v8
# ryko/ holds A.26-A.27 (the first clip_plan_ryko.md, voice in the looks);
# ryko2/ the second (A.28: a voice only in a clip with a spoken line).
cc.BASE = os.path.join(os.path.dirname(OFFICIAL_BASE), "ryko2")
RESOURCES = os.path.join(HERE, "..", "..", "native", "PromptStudio", "Sources", "StudioCore", "Resources")

# Claude's plans, written in the session (2026-12-10) by the v8 instruction
# with clip_plan_ryko.md; the second version moved the teacher's voice from her
# looks into the clip where she speaks (s1 and s3 have no spoken line).
CLAUDE = {
    "s1": {
        "style": "Live-action, soft whites and cool blues with the red of the scarf, a gentle wide-angle lens.",
        "characters": [
            {"name": "snowman", "looks": "A snowman in a red scarf, with coal eyes, a carrot nose and twig arms."},
            {"name": "children", "looks": "Three children of about eight in yellow, green and navy winter jackets "
                                          "and knitted hats."}],
        "setting": "A small snow-covered park in a town.",
        "sound": "Quiet winter ambience with a light music-box melody.",
        "clips": [
            {"title": "目を覚ます", "seconds": 4, "connection": "continuation", "characters": ["snowman"],
             "prompt": "In the snowy park on a bright morning, a medium shot: the snowman's coal eyes blink open and "
                       "its twig arms twitch. Soft wind and a distant bird."},
            {"title": "子どもたちと遊ぶ", "seconds": 6, "connection": "continuation", "characters": ["snowman", "children"],
             "prompt": "The children walk by on the path; the snowman waves a twig arm, and they run over and roll a big "
                       "snowball across the snow together, laughing, as the camera follows sideways."},
            {"title": "夕日", "seconds": 5, "connection": "cut", "characters": ["snowman"],
             "prompt": "At sunset in the empty park, a wide shot from behind: the snowman stands alone in amber light, "
                       "facing the orange sun sinking behind bare trees. Soft wind."},
        ],
        "summary_ja": "赤いマフラーの雪だるまが朝の公園で目を覚まし、子どもたちと雪玉を転がします。最後はカットで夕方になり、雪だるまが一人で夕日を見ます。",
    },
    "s2": {
        "style": "Live-action, warm natural colors, a steady 35mm lens.",
        "characters": [
            {"name": "teacher", "looks": "A woman teacher in her thirties with shoulder-length black hair and a beige "
                                         "cardigan over a white blouse."},
            {"name": "students", "looks": "Students of about ten in white shirts and navy school uniforms."},
            {"name": "boy and girl", "looks": "A boy and a girl of about ten in white shirts and navy uniforms, with "
                                              "black and red school backpacks."}],
        "setting": "A Japanese classroom with a green chalkboard, and the school gate.",
        "sound": "Classroom sounds, then a quiet street after school.",
        "clips": [
            {"title": "黒板に書く", "seconds": 5, "connection": "continuation", "characters": ["teacher"],
             "prompt": "In the classroom in afternoon window light, a medium side shot: the teacher writes \"明日は遠足\" "
                       "in large white chalk letters on the green chalkboard, the chalk tapping and scratching."},
            {"title": "振り返って話す", "seconds": 4, "connection": "continuation", "characters": ["teacher"],
             "prompt": "The teacher, in a bright, clear voice, says <d>[Japanese] 忘れ物しないようにね</d> as she turns from the board to the class, "
                       "smiling, the camera pushing in a little on her face."},
            {"title": "喜ぶ生徒", "seconds": 3, "connection": "continuation", "characters": ["students"],
             "prompt": "At their desks the students raise their hands and cheer, as the camera pans across the room."},
            {"title": "校門で別れる", "seconds": 4, "connection": "cut", "characters": ["boy and girl"],
             "prompt": "At the school gate in low golden late-afternoon sun, a wide shot: the boy and the girl wave to "
                       "each other and walk off in opposite directions. A crow calls in the distance."},
        ],
        "summary_ja": "先生が黒板に「明日は遠足」と書き、振り返って「忘れ物しないようにね」と言い、生徒たちが喜びます。最後はカットで放課後の校門になり、二人の生徒が手を振って別れます。",
    },
    "s3": {
        "style": "Live-action nature film, cold silver and blue tones, a long telephoto lens.",
        "characters": [
            {"name": "wolf", "looks": "A large, lean wolf with silver fur and pale yellow eyes."},
            {"name": "pups", "looks": "Three wolf pups with fluffy gray fur."}],
        "setting": "A snowy mountain ridge in a blizzard, and a small rock cave.",
        "sound": "Roaring wind and blowing snow, then the quiet of the cave.",
        "clips": [
            {"title": "尾根を歩く", "seconds": 5, "connection": "continuation", "characters": ["wolf"],
             "prompt": "On the snowy ridge under gray storm light, the wolf walks through deep snow from left to right, "
                       "the camera tracking alongside. Wind roars; snow crunches under its paws."},
            {"title": "遠吠え", "seconds": 5, "connection": "continuation", "characters": ["wolf"],
             "prompt": "In the thickening blizzard the wolf stops, lifts its head and howls, seen from a low angle as "
                       "snow blows across the frame."},
            {"title": "子狼と眠る", "seconds": 5, "connection": "cut", "characters": ["wolf", "pups"],
             "prompt": "Inside the rock cave in dim shadow, a still close shot: the wolf lies curled up asleep with the "
                       "three pups pressed against its side. Soft breathing and muffled wind."},
        ],
        "summary_ja": "銀色の狼が吹雪の尾根を歩き、立ち止まって遠吠えします。最後はカットで洞窟になり、三匹の子狼と寄り添って眠ります。",
    },
}

# RykoChecks.negative: words about what should not happen (outside lines and quotes).
NEGATIVE = re.compile(r"(?i)\b(no|not|never|without|don't|doesn't|isn't|aren't|won't|cannot|can't|nobody|nothing|"
                      r"neither|nor)\b")
QUALITY = re.compile(r"(?i)\b(masterpiece|8k|4k|highly detailed|ultra[- ]detailed|best quality)\b")


def prose(text):
    return re.sub(r"<d>.*?</d>|\"[^\"\n]*\"", "", text, flags=re.S)


def system_text():
    """ClipPlanner.rykoTemplate: the app's v8 instruction, clip_plan_ryko.md, the reply rule."""
    def read(name):
        with open(os.path.join(RESOURCES, name), encoding="utf-8") as handle:
            return handle.read()
    return read("clip_plan_instruction.md") + read("clip_plan_ryko.md") + plan_eval.reply_rule("v8")


R8_WARNINGS = cc.warnings


def warnings(plan, story):
    """ClipPlanner.check with method .ryko: v8's warnings and negative_phrasing."""
    failed = R8_WARNINGS(plan, story)
    texts = [c["own"] for c in plan["clips"]] + [m["looks"] for m in plan["cast"]] + \
        [plan_eval.text_of(plan["style"]), plan_eval.text_of(plan["sound"])]
    if any(NEGATIVE.search(prose(t)) for t in texts):
        failed.append("negative_phrasing")
    if any(re.search(r"(?i)\bvoices?\b", m["looks"]) for m in plan["cast"]):
        failed.append("voice_in_looks")
    return failed


cc.CLAUDE, cc.system_text, cc.warnings = CLAUDE, system_text, warnings


def words(text):
    return len(prose(text).split())


def measures(record):
    """What the Ryko way changes, measured on one plan."""
    plan = record["plan"]
    own = [c["own"] for c in plan["clips"]]
    looks = [m["looks"] for m in plan["cast"]] or [plan["characters"]]
    sent = [record["common"] + "\n\n" + c["prompt"] for c in plan["clips"]]
    spoken = [c["own"] for c in plan["clips"] if "<d>" in c["own"]]
    texts = own + looks + [plan_eval.text_of(plan["style"]), plan_eval.text_of(plan["sound"])]
    return {
        "clips": len(plan["clips"]),
        "seconds": sum(c["seconds"] for c in plan["clips"]),
        "own_words": round(sum(words(t) for t in own) / len(own), 1),
        "looks_words": round(sum(words(t) for t in looks) / len(looks), 1),
        "sent_words": round(sum(words(t) for t in sent) / len(sent), 1),
        "negatives": sorted({m.group(0).lower() for t in texts for m in NEGATIVE.finditer(prose(t))}),
        "quality_words": sorted({m.group(0).lower() for t in texts for m in QUALITY.finditer(t)}),
        "voice_in_looks": sum(1 for t in looks if re.search(r"(?i)\bvoice\b", t)),
        "line_first": [bool(re.match(r"[^.]*?<d>", t)) for t in spoken],
        "cast": {c["title"]: c["cast"] for c in plan["clips"]},
        "failed": record.get("failed", []),
    }


def load(base, writer, story_id):
    path = os.path.join(base, "plans", writer, story_id + ".json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def command_compare():
    rows = []
    for story in cc.STORIES:
        for writer in cc.WRITERS:
            for way, base in (("official", OFFICIAL_BASE), ("ryko", cc.BASE)):
                record = load(base, writer, story["id"])
                if record is None or not record.get("plan"):
                    rows.append({"story": story["id"], "writer": writer, "way": way,
                                 "missing": record is None, "failed": (record or {}).get("failed")})
                    continue
                rows.append({"story": story["id"], "writer": writer, "way": way, **measures(record)})
    os.makedirs(cc.BASE, exist_ok=True)
    with open(os.path.join(cc.BASE, "compare.json"), "w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=1)
    print("%-3s %-6s %-8s %5s %4s %6s %6s %6s %-14s %5s  %s" % ("st", "writer", "way", "clips", "sec", "own", "looks",
                                                                  "sent", "negatives", "voice", "warnings"))
    for r in rows:
        if "own_words" not in r:
            print("%-3s %-6s %-8s %s" % (r["story"], r["writer"], r["way"], "missing" if r.get("missing") else r.get("failed")))
            continue
        print("%-3s %-6s %-8s %5d %4d %6.1f %6.1f %6.1f %-14s %5d  %s" % (
            r["story"], r["writer"], r["way"], r["clips"], r["seconds"], r["own_words"], r["looks_words"],
            r["sent_words"], ",".join(r["negatives"]) or "-", r["voice_in_looks"], ",".join(r["failed"]) or "-"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    write = sub.add_parser("write")
    write.add_argument("--writer", choices=cc.WRITERS, required=True)
    write.add_argument("--redo", action="store_true")
    sub.add_parser("compare")
    run = sub.add_parser("run")
    run.add_argument("--writer", choices=cc.WRITERS, required=True)
    run.add_argument("--port", type=int, default=8420)
    run.add_argument("--redo", action="store_true")
    run.add_argument("--keep-going", action="store_true")
    args = parser.parse_args()
    if args.command == "write":
        cc.command_write(args)
    elif args.command == "run":
        cc.WRITERS = [args.writer]
        cc.command_run(args)
    else:
        command_compare()


if __name__ == "__main__":
    main()
