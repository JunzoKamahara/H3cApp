#!/usr/bin/env python3
"""R6 of docs/plans/PROMPT_PLAN.ja.md (12.4): clip plans by writer, joined by the standard encoder.

Three short stories, none of them used when the clip-plan instruction was
tuned (A.15) nor in phase 0, each planned by Claude (written in the session
by the app's instruction, kept here), the 4B and the 2B (the helper's clip
planner: the app's instruction and reply rule, one retry with the next seed,
the common prompt put together from style and characters as the app does).
Every plan is generated as one custom-clip chain with the standard text
encoder (light encoders cannot chain); a cut's first picture is made from
that clip's common + clip text by the active image model with the standard
reader, as in H3 (A.14). What is looked at: whether the people and their
traits hold over the clips, the quoted text and lines, sound, and length.

    python3 tools/prompt_r6/clip_compare.py write --writer 4b   # the 4B's plans (native worker)
    python3 tools/prompt_r6/clip_compare.py write --writer 2b
    python3 tools/prompt_r6/clip_compare.py check               # every plan's warnings and lengths
    python3 tools/prompt_r6/clip_compare.py run                 # cut pictures, then the chains
    python3 tools/prompt_r6/clip_compare.py index

"write" takes the GPU lock, so H3cApp must not be generating. "run" needs a
running H3cApp built from this repository with the standard encoder and an
active image model (MiniMax H3 Image in R6); it generates in its own project.
The API token is read from H3cApp's file per request and goes nowhere else.
Plans, pictures, videos and records go to ~/H3cApp-models/prompt-r6/ (not
into Git). Standard library only.
"""
import argparse
import html
import json
import os
import re
import shutil
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for folder in ("prompt_l2", "prompt_h3", "prompt_r2", "prompt_r3"):
    sys.path.insert(0, os.path.join(HERE, "..", folder))
import plan_eval  # noqa: E402
import reader_compare as r2  # noqa: E402
import writer_compare as r3  # noqa: E402
from worker_run import Worker  # noqa: E402

BASE = os.path.expanduser("~/H3cApp-models/prompt-r6")
PLAN_SEED = 20261206
SEED = "20261121"
SIZE = "landscape-medium"
FRAME_SIZE = "672x384"
STEPS = 20
WRITERS = ["claude", "4b", "2b"]

STORIES = [
    {"id": "s1", "target": 15,
     "story": "赤いマフラーを巻いた雪だるまが、雪の公園で目を覚ます。通りかかった子どもたちに手を振り、一緒に雪玉を転がす。"
              "夕方になり、雪だるまが一人で夕日を見る。"},
    {"id": "s2", "target": 15,
     "story": "先生が黒板に「明日は遠足」と書き、振り返って「忘れ物しないようにね」と言う。生徒たちが手を挙げて喜ぶ。"
              "放課後、校門で二人の生徒が手を振って別れる。"},
    {"id": "s3", "target": 15,
     "story": "銀色の毛並みの狼が、雪山の尾根を歩いている。吹雪の中で立ち止まり、遠吠えをする。"
              "場面が変わり、洞窟の中で三匹の子狼と寄り添って眠る。"},
]

# Claude's plans, written in the session (2026-12-06) by the app's
# clip_plan_instruction.md, in the shape the writers return.
CLAUDE = {
    "s1": {
        "style": "Live-action, soft whites and cool blues warming to amber at dusk, natural winter daylight, a gentle wide-angle lens.",
        "characters": "A snowman wearing a red scarf, with a round body of packed snow, coal eyes, a carrot nose and twig arms. "
                      "The children are about eight years old, in puffy winter jackets of yellow, green and navy, with knitted hats and mittens.",
        "setting": "A small snow-covered park in a town, with bare trees and benches, in the morning and at sunset.",
        "sound": "Quiet winter ambience with crunching snow and children's laughter, over a light music-box melody.",
        "clips": [
            {"title": "目を覚ます", "seconds": 4, "connection": "continuation",
             "prompt": "In the snowy park in the morning, the snowman's coal eyes blink open and its twig arms twitch as it wakes. "
                       "The camera pushes in slowly from a medium shot. Soft wind and a distant bird are heard."},
            {"title": "子どもたちと遊ぶ", "seconds": 6, "connection": "continuation",
             "prompt": "Three children walk past on the path; the snowman waves a twig arm, and they run over and roll a big "
                       "snowball across the snow together. The camera follows them sideways at slow speed. Crunching snow and laughter are heard."},
            {"title": "夕日", "seconds": 5, "connection": "cut",
             "prompt": "At sunset in the empty park, the snowman stands alone and looks toward the orange sun sinking behind the "
                       "trees. The camera holds a wide shot from behind it. Only soft wind is heard."},
        ],
        "summary_ja": "赤いマフラーの雪だるまが朝の公園で目を覚まし、子どもたちと雪玉を転がします。最後はカットで夕方になり、雪だるまが一人で夕日を見ます。",
    },
    "s2": {
        "style": "Live-action, warm natural colors, soft afternoon window light, a steady 35mm lens.",
        "characters": "The teacher is a woman in her thirties with shoulder-length black hair, in a beige cardigan over a white blouse. "
                      "The students are about ten years old, in white shirts and navy school uniforms; a boy and a girl among them carry black and red school backpacks.",
        "setting": "A Japanese school classroom with a green chalkboard, and the school gate in the late afternoon.",
        "sound": "Classroom chatter and chalk on the board, then quiet street ambience after school; no music.",
        "clips": [
            {"title": "黒板に書く", "seconds": 5, "connection": "continuation",
             "prompt": "In the classroom, the teacher writes \"明日は遠足\" in large white chalk letters on the green chalkboard, "
                       "the chalk tapping and scratching. The camera holds a medium shot from the side."},
            {"title": "振り返って話す", "seconds": 4, "connection": "continuation",
             "prompt": "The teacher turns to face the class and says in a bright, clear voice <d>[Japanese] 忘れ物しないようにね</d> "
                       "The camera pushes in slightly on her face."},
            {"title": "喜ぶ生徒", "seconds": 3, "connection": "continuation",
             "prompt": "The students raise their hands and cheer at their desks. The camera pans across the room. Excited voices and laughter are heard."},
            {"title": "校門で別れる", "seconds": 4, "connection": "cut",
             "prompt": "At the school gate after school, the boy and the girl wave to each other and walk off in opposite directions. "
                       "The camera holds a wide shot. Light street ambience and a distant crow are heard."},
        ],
        "summary_ja": "先生が黒板に「明日は遠足」と書き、振り返って「忘れ物しないようにね」と言い、生徒たちが喜びます。最後はカットで放課後の校門になり、二人の生徒が手を振って別れます。",
    },
    "s3": {
        "style": "Live-action nature film, cold silver and blue tones, flat storm light outside and dim warm shadows in the cave, a long telephoto lens.",
        "characters": "A silver-furred wolf, large and lean, with pale yellow eyes and frost on its coat. "
                      "Three wolf pups with fluffy gray fur and small rounded ears.",
        "setting": "A wind-swept snowy mountain ridge in a blizzard, and a small rock cave.",
        "sound": "Roaring wind and blowing snow, the wolf's howl, then the quiet breathing of the sleeping wolves; no music.",
        "clips": [
            {"title": "尾根を歩く", "seconds": 5, "connection": "continuation",
             "prompt": "On the snowy mountain ridge, the silver wolf walks steadily through deep snow from left to right. "
                       "The camera tracks alongside at slow speed. Wind roars and snow crunches under its paws."},
            {"title": "遠吠え", "seconds": 5, "connection": "continuation",
             "prompt": "In the thickening blizzard, the wolf stops, lifts its head and howls. The camera holds a low angle as snow "
                       "blows across the frame. The long howl rises over the wind."},
            {"title": "子狼と眠る", "seconds": 5, "connection": "cut",
             "prompt": "Inside the rock cave, the wolf lies curled up with the three pups pressed against its side, all asleep. "
                       "The camera holds a still, close shot. Soft breathing and the muffled wind outside are heard."},
        ],
        "summary_ja": "銀色の狼が吹雪の尾根を歩き、立ち止まって遠吠えします。最後はカットで洞窟になり、三匹の子狼と寄り添って眠ります。",
    },
}


def common_of(plan):
    """ClipPlanner.assembleCommon, with its split of two descriptions run
    together ("A silver-furred wolf A three-eyed cat")."""
    def sentence(text):
        text = re.sub(r"([a-z]) (A|An) (?=[a-z])", r"\1. \2 ", plan_eval.text_of(text))
        return plan_eval.sentence(text)
    parts = [sentence(plan["style"])]
    characters = plan_eval.text_of(plan["characters"]).strip()
    if characters.lower().rstrip(".") not in ("none", ""):
        parts.append(sentence(characters))
    return " ".join(p for p in parts if p)


# ClipPlanner.exampleTraits: the instruction's example traits, and the
# Japanese that would justify them.
EXAMPLE_TRAITS = [(r"(?i)three-eyed", r"三つ目"), (r"(?i)horned", r"角"), (r"(?i)missing eye|one-eyed", r"片目|隻眼"),
                  (r"(?i)\bmask\b", r"面|マスク|仮面")]


def plan_path(writer, story_id):
    return os.path.join(BASE, "plans", writer, story_id + ".json")


def system_text():
    # v6, as R6 ran it (the app moved on to v8, A.24).
    return (open(os.path.join(HERE, "..", "prompt_h3", "templates", "v6", "clip_plan_instruction.md"),
                 encoding="utf-8").read() + plan_eval.reply_rule("v6"))


def user_text(story):
    return "target length: %d seconds\n\nThe user's story:\n%s" % (story["target"], story["story"])


def parse(text):
    """ClipPlanner.parse: the six keys, clips clamped to 3-15 s, the first a continuation."""
    body = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", body, re.S)
    try:
        plan = json.loads(fenced.group(1) if fenced else body)
    except ValueError:
        return None
    if not isinstance(plan, dict) or set(plan) != set(plan_eval.keys("v6")) or \
            not isinstance(plan.get("clips"), list) or not plan["clips"]:
        return None
    clips = []
    for index, item in enumerate(plan["clips"]):
        if not isinstance(item, dict) or not isinstance(item.get("prompt"), str):
            return None
        try:
            seconds = int(item.get("seconds", 5))
        except (TypeError, ValueError):
            seconds = 5
        connection = "continuation" if index == 0 else (
            item.get("connection") if item.get("connection") in ("continuation", "cut") else "continuation")
        clips.append({"title": item.get("title") or "クリップ %d" % (index + 1), "seconds": min(max(seconds, 3), 15),
                      "connection": connection, "prompt": item["prompt"]})
    return dict(plan, clips=clips)


def warnings(plan, story):
    """ClipPlanner.check and commonWarnings, as plan_eval scores them."""
    common = common_of(plan)
    failed = []
    if not 2 <= len(plan["clips"]) <= 6:
        failed.append("clip_count")
    if abs(plan_eval.total_seconds(plan["clips"]) - story["target"]) > max(3, story["target"] * 0.3):
        failed.append("length_off_target")
    every = common + "\n" + "\n".join(c["prompt"] for c in plan["clips"])
    prose = re.sub(r"<d>.*?</d>|\"[^\"\n]*\"", "", every, flags=re.S)
    if plan_eval.CJK.search(prose):
        failed.append("not_english_outside_quotes")
    if any(next(g for g in m.groups() if g) not in every for m in plan_eval.QUOTED.finditer(story["story"])):
        failed.append("quoted_text_not_verbatim")
    if not plan_eval.CJK.search(plan_eval.text_of(plan["summary_ja"])):
        failed.append("summary_not_japanese")
    if plan_eval.ACTION.search(common):
        failed.append("action_in_common")
    places = {w for w in re.findall(r"[a-z]{4,}", plan_eval.text_of(plan["setting"]).lower()) if w not in plan_eval.STOP}
    if any(re.search(r"\b%s\b" % w, common.lower()) for w in places):
        failed.append("place_in_common")
    if any(re.search(english, common) and not re.search(japanese, story["story"]) for english, japanese in EXAMPLE_TRAITS):
        failed.append("trait_not_in_story")
    return failed


def save(path, record):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=1)


def command_write(args):
    if args.writer == "claude":
        for story in STORIES:
            plan = parse(json.dumps(CLAUDE[story["id"]], ensure_ascii=False))
            save(plan_path("claude", story["id"]), {"story": story, "writer": "claude", "plan": plan,
                                                     "common": common_of(plan),
                                                     "failed": warnings(plan, story)})
        return
    worker = Worker(r3.WORKER, os.path.join(r3.ENCODERS, r3.MODELS[args.writer]), 4096)
    print("ready:", {k: worker.ready.get(k) for k in ("event", "model", "wall_to_ready")}, flush=True)
    for index, story in enumerate(STORIES, 1):
        path = plan_path(args.writer, story["id"])
        if os.path.exists(path) and not args.redo:
            continue
        tries, plan = [], None
        for attempt in range(2):
            request_id = "%s_%s_%d" % (args.writer, story["id"], attempt)
            began = time.time()
            worker.send({"type": "generate", "id": request_id, "system": system_text(), "user": user_text(story),
                         "max_new": 2048, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                         "seed": PLAN_SEED + 10 * index + attempt})
            result, _ = worker.until("result", request_id)
            tries.append({"seed": PLAN_SEED + 10 * index + attempt, "seconds": round(time.time() - began, 2),
                          **{k: result.get(k) for k in ("event", "stop", "tokens", "prompt_tokens", "text", "message")}})
            plan = parse(result.get("text", "")) if result.get("event") == "result" else None
            if plan is not None:
                break
        record = {"story": story, "writer": args.writer, "model": r3.MODELS[args.writer], "tries": tries, "plan": plan}
        if plan is None:
            record["failed"] = ["no_json"]
        else:
            record.update(common=common_of(plan), failed=warnings(plan, story))
        save(path, record)
        print("%s %s %s %s" % (time.strftime("%H:%M:%S"), story["id"], "%.0f s" % sum(t["seconds"] for t in tries),
                               ",".join(record["failed"]) or "no warnings"), flush=True)
    print("exit:", worker.close(), flush=True)


def load(writer, story_id):
    path = plan_path(writer, story_id)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        record = json.load(handle)
    if record.get("plan") is not None:
        record.update(common=common_of(record["plan"]), failed=warnings(record["plan"], record["story"]))
    return record


def frame_path(writer, story_id, index):
    return os.path.join(BASE, "gen", "frames", "%s_w%s_clip%d.png" % (story_id, writer, index + 1))


def chain_body(record, writer, story_id):
    plan = record["plan"]
    clips = []
    for index, clip in enumerate(plan["clips"]):
        item = {"seconds": clip["seconds"], "prompt": clip["prompt"]}
        if index > 0:
            item["audio"] = "none"
            if clip["connection"] == "cut":
                item.update(images="frames", first_frame_path=frame_path(writer, story_id, index))
            else:
                item["images"] = "same"
        clips.append(item)
    return {"kind": "video", "text_encoder": "standard", "prompt": record["common"], "size_profile": SIZE,
            "steps": STEPS, "seed": SEED, "speed_mode": "quality", "reuse": 2, "loras": [], "count": 1, "clips": clips}


def wait(port, job_id):
    while True:
        time.sleep(5)
        status, job = r2.call(port, "GET", "/api/jobs/" + job_id)
        if status == 200 and job.get("state") in ("completed", "failed", "cancelled", "interrupted"):
            return job


def make_frame(args, record, writer, story_id, index):
    path = frame_path(writer, story_id, index)
    if os.path.exists(path) and not args.redo:
        return "kept"
    clip = record["plan"]["clips"][index]
    body = {"kind": "image", "prompt": record["common"] + "\n\n" + clip["prompt"], "image_size": FRAME_SIZE,
            "seed": SEED, "count": 1, "text_encoder": "standard",
            "client_request_id": "r6-frame-%s-%s-%d-%s" % (story_id, writer, index + 1, uuid.uuid4().hex[:6])}
    status, reply = r2.call(args.port, "POST", "/api/generate", body)
    if status != 202:
        return "refused: %s %s" % (status, json.dumps(reply, ensure_ascii=False)[:300])
    job = wait(args.port, reply["job_id"])
    if job.get("state") != "completed" or not job.get("result"):
        return "failed: %s %s" % (job.get("state"), job.get("message"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    shutil.copyfile(job["result"], path)
    save(path[:-4] + ".json", {"request": body, "job": job})
    return "made"


def make_chain(args, record, writer, story_id):
    out_dir = os.path.join(BASE, "gen")
    video, record_path = os.path.join(out_dir, "%s_w%s.mp4" % (story_id, writer)), os.path.join(out_dir, "%s_w%s.json" % (story_id, writer))
    if os.path.exists(video) and os.path.exists(record_path) and not args.redo:
        return "kept"
    body = chain_body(record, writer, story_id)
    body["client_request_id"] = "r6-%s-%s-%s" % (story_id, writer, uuid.uuid4().hex[:6])
    swap_before = r2.swap_used()
    started = time.time()
    status, reply = r2.call(args.port, "POST", "/api/generate", body)
    if status != 202:
        return "refused: %s %s" % (status, json.dumps(reply, ensure_ascii=False)[:300])
    job = wait(args.port, reply["job_id"])
    wall = time.time() - started
    if job.get("state") != "completed":
        return "failed: %s %s" % (job.get("state"), job.get("message"))
    joined = [o for o in job.get("outputs", []) if o.get("joined_clips")]
    result = (joined[0]["path"] if len(joined) == 1 else job.get("result"))
    if not result or not os.path.exists(result):
        return "failed: no joined video (%s)" % json.dumps(job, ensure_ascii=False)[:300]
    shutil.copyfile(result, video)
    _, caps = r2.call(args.port, "GET", "/api/capabilities")
    save(record_path, {"story": record["story"], "writer": writer, "plan": record["plan"], "common": record["common"],
                       "request": body, "job": job, "wall_seconds": round(wall, 1), "swap_used_before": swap_before,
                       "swap_used_after": r2.swap_used(), "expected_seconds": plan_eval.total_seconds(record["plan"]["clips"]),
                       "build": (caps or {}).get("build"), "app_version": (caps or {}).get("app_version")})
    return "made in %.0f s" % wall


def open_project(port):
    folder = os.path.join(BASE, "project", "prompt-r6")
    _, project = r2.call(port, "GET", "/api/project")
    if os.path.realpath(project.get("path") or "") == os.path.realpath(folder):
        return
    if os.path.isdir(folder):
        status, answer = r2.call(port, "POST", "/api/project/open", {"path": folder})
    else:
        os.makedirs(os.path.dirname(folder), exist_ok=True)
        status, answer = r2.call(port, "POST", "/api/project/new", {"name": "prompt-r6", "directory": os.path.dirname(folder)})
    _, project = r2.call(port, "GET", "/api/project")
    if os.path.realpath(project.get("path") or "") != os.path.realpath(folder):
        sys.exit("could not open the comparison's project: %s %s" % (status, answer))


def command_check(args):
    for story in STORIES:
        for writer in WRITERS:
            record = load(writer, story["id"])
            if record is None or record.get("plan") is None:
                print("%s %-6s %s" % (story["id"], writer, "no plan" if record is None else "no_json"))
                continue
            clips = record["plan"]["clips"]
            print("%s %-6s %d clips %s = %.2f s | %s" % (
                story["id"], writer, len(clips), "+".join("%d%s" % (c["seconds"], "c" if c["connection"] == "cut" else "")
                                                          for c in clips),
                plan_eval.total_seconds(clips), ",".join(record["failed"]) or "no warnings"))
            print("        common: %s" % record["common"])


def command_run(args):
    r2.ready(args.port)
    open_project(args.port)
    for story in STORIES:
        for writer in WRITERS:
            record = load(writer, story["id"])
            if record is None or record.get("plan") is None:
                print("%s %s skipped: no plan" % (story["id"], writer), flush=True)
                continue
            for index, clip in enumerate(record["plan"]["clips"]):
                if index > 0 and clip["connection"] == "cut":
                    outcome = make_frame(args, record, writer, story["id"], index)
                    print("%s %s %-6s frame %d %s" % (time.strftime("%H:%M:%S"), story["id"], writer, index + 1, outcome), flush=True)
                    if outcome.startswith(("failed", "refused")):
                        sys.exit(1)
            outcome = make_chain(args, record, writer, story["id"])
            print("%s %s %-6s chain %s" % (time.strftime("%H:%M:%S"), story["id"], writer, outcome), flush=True)
            write_index()
            if outcome.startswith(("failed", "refused")) and not args.keep_going:
                sys.exit(1)


def write_index():
    rows = []
    for story in STORIES:
        rows.append('<h2>%s — %s（%d 秒）</h2><table>' % (story["id"], html.escape(story["story"]), story["target"]))
        for writer in WRITERS:
            record = load(writer, story["id"])
            if record is None or record.get("plan") is None:
                continue
            video = "%s_w%s.mp4" % (story["id"], writer)
            media = ('<video src="%s" controls preload="metadata" width="480"></video>' % video
                     if os.path.exists(os.path.join(BASE, "gen", video)) else "")
            clips = "".join("<li>%s（%d 秒、%s）%s</li>" % (html.escape(c["title"]), c["seconds"], c["connection"],
                                                          html.escape(c["prompt"])) for c in record["plan"]["clips"])
            rows.append("<tr><th>%s</th><td>%s</td><td><p><b>common</b> %s</p><ol>%s</ol></td></tr>"
                        % (writer, media, html.escape(record["common"]), clips))
        rows.append("</table>")
    os.makedirs(os.path.join(BASE, "gen"), exist_ok=True)
    with open(os.path.join(BASE, "gen", "index.html"), "w", encoding="utf-8") as handle:
        handle.write("<!doctype html><meta charset=utf-8><title>R6 clip plans</title><style>"
                     "body{font:13px system-ui;margin:16px}td,th{vertical-align:top;padding:4px}th{text-align:left}"
                     "</style><p>Standard encoder, %s, %d steps, seed %s.</p>%s" % (SIZE, STEPS, SEED, "".join(rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["write", "check", "run", "index"])
    parser.add_argument("--writer", choices=WRITERS)
    parser.add_argument("--port", type=int, default=8420)
    parser.add_argument("--redo", action="store_true", help="make again what is already made")
    parser.add_argument("--keep-going", action="store_true", help="go on after a failure")
    args = parser.parse_args()
    if args.command == "write":
        if not args.writer:
            parser.error("write needs --writer")
        command_write(args)
    elif args.command == "check":
        command_check(args)
    elif args.command == "run":
        command_run(args)
    else:
        write_index()


if __name__ == "__main__":
    main()
