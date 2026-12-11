#!/usr/bin/env python3
"""A.24 of docs/plans/PROMPT_PLAN.ja.md: R6's stories again, with the clip-plan instruction v8.

R6 found that the common prompt (the style and everyone's looks, in front of
every clip) put people into clips where the story has none, and that a time
of day in the style held for every clip. v8 lists the characters one by one
and has each clip name the ones it shows; the app puts the style in front of
every clip and a character's looks only in front of the clips that show them.
This runs R6 (clip_compare.py) again with v8: the same stories, writers, plan
seeds, generation settings and seed, so the videos compare one to one.

    python3 tools/prompt_r6/cast_compare.py write --writer claude
    python3 tools/prompt_r6/cast_compare.py write --writer 4b   # the native worker; takes the GPU lock
    python3 tools/prompt_r6/cast_compare.py write --writer 2b
    python3 tools/prompt_r6/cast_compare.py check
    python3 tools/prompt_r6/cast_compare.py run
    python3 tools/prompt_r6/cast_compare.py index

In a saved plan each clip keeps the writer's own text in "own" and the cast
by name in "cast"; its "prompt" is what goes to H3cApp as the clip's text
(ProjectClip.clipText: the looks of its characters, then "own"), so R6's
request, picture and page code use it as it is. Output goes to
~/H3cApp-models/prompt-r6/v8/ (not into Git). Standard library only.
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import clip_compare as cc  # noqa: E402

plan_eval = cc.plan_eval
cc.BASE = os.path.join(cc.BASE, "v8")

# Claude's plans, written in the session (2026-12-06) by the v8 instruction.
# The clip texts are R6's, with the light moved from the style into them.
CLAUDE = {
    "s1": {
        "style": "Live-action, soft whites and cool blues with the red of the scarf, a gentle wide-angle lens.",
        "characters": [
            {"name": "snowman", "looks": "A snowman wearing a red scarf, with a round body of packed snow, coal eyes, "
                                         "a carrot nose and twig arms."},
            {"name": "children", "looks": "Children of about eight years old, in puffy winter jackets of yellow, green "
                                          "and navy, with knitted hats and mittens."}],
        "setting": "A small snow-covered park in a town, with bare trees and benches, in the morning and at sunset.",
        "sound": "Quiet winter ambience with crunching snow and children's laughter, over a light music-box melody.",
        "clips": [
            {"title": "目を覚ます", "seconds": 4, "connection": "continuation", "characters": ["snowman"],
             "prompt": "In the snowy park on a bright, cool morning, the snowman's coal eyes blink open and its twig arms "
                       "twitch as it wakes. The camera pushes in slowly from a medium shot. Soft wind and a distant bird are heard."},
            {"title": "子どもたちと遊ぶ", "seconds": 6, "connection": "continuation", "characters": ["snowman", "children"],
             "prompt": "In the same morning light, three children walk past on the path; the snowman waves a twig arm, and "
                       "they run over and roll a big snowball across the snow together. The camera follows them sideways at "
                       "slow speed. Crunching snow and laughter are heard."},
            {"title": "夕日", "seconds": 5, "connection": "cut", "characters": ["snowman"],
             "prompt": "At sunset in the empty park, in warm amber light, the snowman stands alone and looks toward the "
                       "orange sun sinking behind the trees. The camera holds a wide shot from behind it. Only soft wind is heard."},
        ],
        "summary_ja": "赤いマフラーの雪だるまが朝の公園で目を覚まし、子どもたちと雪玉を転がします。最後はカットで夕方になり、雪だるまが一人で夕日を見ます。",
    },
    "s2": {
        "style": "Live-action, warm natural colors, a steady 35mm lens.",
        "characters": [
            {"name": "teacher", "looks": "A teacher, a woman in her thirties with shoulder-length black hair, in a beige "
                                         "cardigan over a white blouse."},
            {"name": "students", "looks": "Students of about ten years old, in white shirts and navy school uniforms."},
            {"name": "boy and girl", "looks": "A boy and a girl of about ten, in white shirts and navy school uniforms, "
                                              "with black and red school backpacks."}],
        "setting": "A Japanese school classroom with a green chalkboard, and the school gate in the late afternoon.",
        "sound": "Classroom chatter and chalk on the board, then quiet street ambience after school; no music.",
        "clips": [
            {"title": "黒板に書く", "seconds": 5, "connection": "continuation", "characters": ["teacher"],
             "prompt": "In the classroom in soft afternoon window light, the teacher writes \"明日は遠足\" in large white "
                       "chalk letters on the green chalkboard, the chalk tapping and scratching. The camera holds a medium shot from the side."},
            {"title": "振り返って話す", "seconds": 4, "connection": "continuation", "characters": ["teacher"],
             "prompt": "The teacher turns to face the class and says in a bright, clear voice <d>[Japanese] 忘れ物しないようにね</d> "
                       "The camera pushes in slightly on her face."},
            {"title": "喜ぶ生徒", "seconds": 3, "connection": "continuation", "characters": ["students"],
             "prompt": "The students raise their hands and cheer at their desks. The camera pans across the room. "
                       "Excited voices and laughter are heard."},
            {"title": "校門で別れる", "seconds": 4, "connection": "cut", "characters": ["boy and girl"],
             "prompt": "At the school gate after school, in low golden late-afternoon sun, the boy and the girl wave to "
                       "each other and walk off in opposite directions. The camera holds a wide shot. Light street ambience "
                       "and a distant crow are heard."},
        ],
        "summary_ja": "先生が黒板に「明日は遠足」と書き、振り返って「忘れ物しないようにね」と言い、生徒たちが喜びます。最後はカットで放課後の校門になり、二人の生徒が手を振って別れます。",
    },
    "s3": {
        "style": "Live-action nature film, cold silver and blue tones, a long telephoto lens.",
        "characters": [
            {"name": "wolf", "looks": "A silver-furred wolf, large and lean, with pale yellow eyes and frost on its coat."},
            {"name": "pups", "looks": "Three wolf pups with fluffy gray fur and small rounded ears."}],
        "setting": "A wind-swept snowy mountain ridge in a blizzard, and a small rock cave.",
        "sound": "Roaring wind and blowing snow, the wolf's howl, then the quiet breathing of the sleeping wolves; no music.",
        "clips": [
            {"title": "尾根を歩く", "seconds": 5, "connection": "continuation", "characters": ["wolf"],
             "prompt": "On the snowy mountain ridge under flat gray storm light, the silver wolf walks steadily through deep "
                       "snow from left to right. The camera tracks alongside at slow speed. Wind roars and snow crunches under its paws."},
            {"title": "遠吠え", "seconds": 5, "connection": "continuation", "characters": ["wolf"],
             "prompt": "In the thickening blizzard, the wolf stops, lifts its head and howls. The camera holds a low angle "
                       "as snow blows across the frame. The long howl rises over the wind."},
            {"title": "子狼と眠る", "seconds": 5, "connection": "cut", "characters": ["wolf", "pups"],
             "prompt": "Inside the rock cave, in dim warm shadow, the wolf lies curled up with the three pups pressed "
                       "against its side, all asleep. The camera holds a still, close shot. Soft breathing and the muffled "
                       "wind outside are heard."},
        ],
        "summary_ja": "銀色の狼が吹雪の尾根を歩き、立ち止まって遠吠えします。最後はカットで洞窟になり、三匹の子狼と寄り添って眠ります。",
    },
}

TIME = re.compile(r"(?i)\b(dawn|sunrise|morning|noon|midday|afternoon|dusk|sunset|twilight|evening|night|nighttime|"
                  r"golden hour|daylight|moonlight|blizzard|snowstorm|rainstorm|storm)\b")


def sentence(text):
    """ClipPlanner.sentence."""
    text = re.sub(r"([a-z]) (A|An) (?=[a-z])", r"\1. \2 ", plan_eval.text_of(text))
    return plan_eval.sentence(text)


def same_name(a, b):
    def key(s):
        return re.sub(r"^the\s+", "", str(s).lower().strip())
    return bool(key(a)) and key(a) == key(b)


def names(text, name):
    """ClipPlanner.names: every word of the name (or its plural or singular) in the text."""
    words = [w for w in re.findall(r"[a-z]+", name.lower()) if w not in ("the", "and", "of", "with")]
    found = set(re.findall(r"[a-z]+", text.lower()))
    return bool(words) and all(w in found or (w[:-1] if w.endswith("s") else w + "s") in found for w in words)


def common_of(plan):
    """ClipPlanner.assembleCommon: the style; everyone's looks only for a plan without a cast."""
    parts = [sentence(plan["style"])]
    if not plan["cast"]:
        characters = plan_eval.text_of(plan["characters"]).strip()
        if characters.lower().rstrip(".") not in ("none", ""):
            parts.append(sentence(characters))
    return " ".join(p for p in parts if p)


def parse(text):
    """ClipPlanner.parse (v8): the cast by name, each clip's characters, "prompt" = looks + own."""
    body = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", body, re.S)
    try:
        plan = json.loads(fenced.group(1) if fenced else body)
    except ValueError:
        return None
    if not isinstance(plan, dict) or set(plan) != set(plan_eval.keys("v8")) or \
            not isinstance(plan.get("clips"), list) or not plan["clips"]:
        return None
    cast, characters = [], ""
    entries = plan["characters"]
    if isinstance(entries, list) and all(isinstance(e, dict) for e in entries):
        for entry in entries:
            if not isinstance(entry.get("looks"), (str, list)):
                return None
            cast.append({"name": plan_eval.text_of(entry.get("name", "")).strip(),
                         "looks": plan_eval.text_of(entry["looks"]).strip()})
    elif isinstance(entries, (str, list)):
        characters = plan_eval.text_of(entries)
    else:
        return None
    clips, unknown = [], []
    for index, item in enumerate(plan["clips"]):
        if not isinstance(item, dict) or not isinstance(item.get("prompt"), str):
            return None
        try:
            seconds = int(item.get("seconds", 5))
        except (TypeError, ValueError):
            seconds = 5
        connection = "continuation" if index == 0 else (
            item.get("connection") if item.get("connection") in ("continuation", "cut") else "continuation")
        listed = item.get("characters")
        if isinstance(listed, str):
            listed = [listed]
        if isinstance(listed, list):
            seen = []
            for name in listed:
                match = next((m["name"] for m in cast if same_name(m["name"], name)), None)
                if match is None:
                    unknown.append(str(name))
                elif match not in seen:
                    seen.append(match)
            inferred = False
        else:
            seen, inferred = [m["name"] for m in cast if names(item["prompt"], m["name"])], True
        firsts = [m for i, m in enumerate(cast) if all(not same_name(m["name"], c["name"]) for c in cast[:i])]
        members = [m for m in firsts if m["name"] in seen]
        looks = " ".join(s for s in (sentence(m["looks"]) for m in members) if s)
        own = item["prompt"].strip()
        clips.append({"title": item.get("title") or "クリップ %d" % (index + 1), "seconds": min(max(seconds, 3), 15),
                      "connection": connection, "cast": [m["name"] for m in members], "cast_inferred": inferred,
                      "own": own, "prompt": (looks + " " + own).strip() if looks else own})
    return dict(plan, characters=characters, cast=cast, clips=clips, unknown_names=unknown)


def warnings(plan, story):
    """ClipPlanner.check (v8): R6's warnings on the common text, plus the cast's."""
    failed = [w for w in R6_WARNINGS(plan, story) if w != "trait_not_in_story"]
    common = common_of(plan)
    if TIME.search(common):
        failed.append("time_in_common")
    looks = " ".join([plan["characters"]] + [m["looks"] for m in plan["cast"]])
    if any(re.search(english, looks) and not re.search(japanese, story["story"]) for english, japanese in cc.EXAMPLE_TRAITS):
        failed.append("trait_not_in_story")
    if any(not any(m["name"] in c["cast"] for c in plan["clips"]) for m in plan["cast"]):
        failed.append("character_in_no_clip")
    if any(m["name"] not in c["cast"] and names(c["own"], m["name"]) for c in plan["clips"] for m in plan["cast"]):
        failed.append("character_named_not_listed")
    if plan["unknown_names"]:
        failed.append("unknown_character_in_clip")
    if not plan["cast"] and plan["characters"]:
        failed.append("characters_not_listed")
    return failed


def system_text():
    return (open(os.path.join(HERE, "..", "prompt_h3", "templates", "v8", "clip_plan_instruction.md"),
                 encoding="utf-8").read() + plan_eval.reply_rule("v8"))


R6_WARNINGS = cc.warnings
cc.CLAUDE, cc.common_of, cc.parse, cc.warnings, cc.system_text = CLAUDE, common_of, parse, warnings, system_text


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    write = sub.add_parser("write")
    write.add_argument("--writer", choices=cc.WRITERS, required=True)
    write.add_argument("--redo", action="store_true")
    sub.add_parser("check").add_argument("--cast", action="store_true", help="also each clip's characters")
    run = sub.add_parser("run")
    run.add_argument("--port", type=int, default=8420)
    run.add_argument("--redo", action="store_true")
    run.add_argument("--keep-going", action="store_true")
    sub.add_parser("index")
    args = parser.parse_args()
    if args.command == "write":
        cc.command_write(args)
    elif args.command == "check":
        cc.command_check(args)
        for story in cc.STORIES:
            for writer in cc.WRITERS:
                record = cc.load(writer, story["id"])
                if record and record.get("plan"):
                    plan = record["plan"]
                    print("%s %-6s cast %s" % (story["id"], writer, " | ".join("%s: %s" % (m["name"], m["looks"]) for m in plan["cast"])
                                               or "(none) " + plan["characters"]))
                    for c in plan["clips"]:
                        print("        %-12s %s%s" % (c["title"], ",".join(c["cast"]) or "-", " (inferred)" if c["cast_inferred"] else ""))
    elif args.command == "run":
        cc.command_run(args)
    else:
        cc.write_index()


if __name__ == "__main__":
    main()
