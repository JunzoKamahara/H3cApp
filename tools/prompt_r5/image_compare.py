#!/usr/bin/env python3
"""R5 of docs/plans/PROMPT_PLAN.ja.md (12.4): pictures, edits and videos from a picture.

Three small parts, each crossing who writes the prompt with who reads it:

- t2i: four picture requests (one person, a sign with kanji, three people,
  balloons by count and color), written by nobody (the user's Japanese), the
  4B and the 2B with the helper's image instruction at "standard", and read
  by the standard text encoder, the 4B, the 2B and the Qwen3.5-9B (MLX 4-bit), over two
  seeds, with MiniMax H3 Image.
- edit: four edits of t2i's pictures (the 4B's, read by the standard, first
  seed): change the sign's text, change one balloon's color, change the
  umbrella's color, remove one of three people. The helper has no edit
  writer, so the writers are the user's Japanese, the 4B's translate-only
  English and an English written by Claude; the readers are those an edit
  takes (standard and the Qwen3.5-9B in MLX 4-bit; the BF16 9B is not set
  up here, as in R2).
- i2v: three of phase 0's picture-to-video requests (a person waves, a woman
  speaks a Japanese line, a robot puts a box on a shelf), from first frames
  made here by MiniMax H3 Image with the standard reader from fixed English
  descriptions (Claude's). Written by phase 0's Claude "standard", the 4B and
  the 2B (the helper's video instruction; they cannot see the picture), read
  by the standard, the 4B and the 2B, one seed.

    python3 tools/prompt_r5/image_compare.py write --writer 4b   # the 4B's pictures, videos and translations
    python3 tools/prompt_r5/image_compare.py write --writer 2b
    python3 tools/prompt_r5/image_compare.py check               # validate the video requests
    python3 tools/prompt_r5/image_compare.py run --part t2i      # then edit, frames, i2v
    python3 tools/prompt_r5/image_compare.py index

"write" runs the helper's worker (h3_llm_worker) as R3 did; it takes the GPU
lock, so H3cApp must not be generating. "run" needs a running H3cApp built
from this repository whose active image model is MiniMax H3 Image and whose
light text encoders are set up; it generates in its own project. The picture
size is fixed per part (the writer's aspect_ratio is recorded, not used), so
only the prompt and the reader change. The API token is read from H3cApp's
file for every request and goes nowhere else. Texts, pictures, videos and
records go to ~/H3cApp-models/prompt-r5/ (not into Git). Standard library only.
"""
import argparse
import html
import json
import os
import shutil
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for folder in ("prompt_phase0", "prompt_l2", "prompt_h1", "prompt_r2", "prompt_r3"):
    sys.path.insert(0, os.path.join(HERE, "..", folder))
import enhance  # noqa: E402
import reader_compare as r2  # noqa: E402
import template_eval  # noqa: E402
import writer_compare as r3  # noqa: E402
from worker_run import Worker  # noqa: E402

BASE = os.path.expanduser("~/H3cApp-models/prompt-r5")
P0_TEXT = os.path.expanduser("~/H3cApp-models/prompt-p0/text/full")
IMAGE_KEYS = ["expanded_caption", "aspect_ratio", "summary_ja"]
WRITER_SEED = 20261205
SEEDS = ["20261121", "20261122"]
PICTURE_SIZE = "1344x768"
VIDEO_SEED = "20261121"

T2I = [
    {"id": "p01", "prompt": "雨の夜の交差点で、赤い傘をさした女性がこちらを振り返っている"},
    {"id": "p02", "prompt": "古い喫茶店の入口。看板に「珈琲 月光」と書かれていて、エプロン姿の店主がドアの前に立っている",
     "screen_text": ["珈琲 月光"]},
    {"id": "p03", "prompt": "学校の屋上で、三人の高校生が並んで座って弁当を食べている"},
    {"id": "p04", "prompt": "3つの青い風船と1つの黄色い風船が、灰色の空に浮かんでいる"},
]
T2I_WRITERS = ["original", "4b", "2b"]
T2I_READERS = [("standard", "standard"), ("4b", "qwen3vl-4b"), ("2b", "qwen3vl-2b"), ("9b-mlx4", "qwen3.5-9b-mlx4")]

EDITS = [
    {"id": "e01", "source": "p02", "prompt": "<Picture 1> の看板の文字を「珈琲 星空」に変える", "screen_text": ["珈琲 星空"],
     "claude": "In <Picture 1>, change the text on the café sign so that it reads \"珈琲 星空\". Keep everything else "
               "exactly as it is: the shop front, the owner, the light and the framing."},
    {"id": "e02", "source": "p04", "prompt": "<Picture 1> の黄色い風船を赤い風船に変える",
     "claude": "In <Picture 1>, change the yellow balloon into a red balloon. Keep the three blue balloons, the gray "
               "sky and the composition exactly as they are."},
    {"id": "e03", "source": "p01", "prompt": "<Picture 1> の女性の傘を青い傘に変える",
     "claude": "In <Picture 1>, change the woman's red umbrella into a blue umbrella. Keep the woman, her pose, the "
               "rainy night intersection and the framing exactly as they are."},
    {"id": "e04", "source": "p03", "prompt": "<Picture 1> のいちばん右の生徒を消して、二人にする",
     "claude": "In <Picture 1>, remove the student on the far right so that only two students remain, sitting side "
               "by side. Fill the space with the rooftop behind them, and keep the other two students, the setting "
               "and the light exactly as they are."},
]
EDIT_SOURCE = ("4b", "standard", SEEDS[0])
EDIT_WRITERS = ["original", "english-4b", "claude"]
EDIT_READERS = [("standard", "standard"), ("9b-mlx4", "qwen3.5-9b-mlx4")]

FRAMES = {
    "i01": "A photograph of a man in his forties with short black hair and a navy sweater, standing in a bright "
           "living room, facing the camera with a calm, neutral expression, framed from the waist up, soft daylight "
           "from a window on the left, realistic, shallow depth of field.",
    "i04": "A photograph of a young Japanese woman with shoulder-length black hair in a white blouse, sitting at a "
           "wooden kitchen table by a window in the morning, looking at the camera with a calm expression, framed "
           "from the chest up, warm morning light, realistic.",
    "i06": "A photograph of a white humanoid robot standing in a warehouse aisle next to a gray metal shelf, a "
           "closed cardboard box on the concrete floor in front of it, the whole robot visible from head to feet, "
           "bright even overhead lighting, realistic.",
}
I2V_WRITERS = ["claude", "4b", "2b"]
I2V_READERS = [("standard", "standard"), ("4b", "qwen3vl-4b"), ("2b", "qwen3vl-2b")]


def i2v_cases():
    with open(r2.CASES) as handle:
        return [c for c in json.load(handle)["cases"] if c["id"] in FRAMES]


def text_path(writer, task, case_id):
    return os.path.join(BASE, "text", writer, "%s_%s.json" % (case_id, task))


def image_system():
    return (open(os.path.join(r3.RESOURCES, "image_instruction.md"), encoding="utf-8").read()
            + template_eval.reply_rule(IMAGE_KEYS))


def save(path, record):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=1)


def command_write(args):
    model_dir = os.path.join(r3.ENCODERS, r3.MODELS[args.writer])
    worker = Worker(r3.WORKER, model_dir, 4096)
    print("ready:", {k: worker.ready.get(k) for k in ("event", "model", "wall_to_ready")}, flush=True)
    items = [("image", case) for case in T2I] + [("video", case) for case in i2v_cases()]
    if args.writer == "4b":
        items += [("translate", case) for case in EDITS]
    for index, (task, case) in enumerate(items, 1):
        path = text_path(args.writer, task, case["id"])
        if os.path.exists(path) and not args.redo:
            continue
        quoted = template_eval.spans(case["prompt"])
        seed = WRITER_SEED + 10 * index
        if task == "image":
            system, keys = image_system(), IMAGE_KEYS
            user = "level: standard\n\nThe user's text:\n" + case["prompt"]
        elif task == "video":
            system, keys = r3.video_system(), r3.VIDEO_KEYS
            user = enhance.user_text(case, "standard")
        else:
            system, keys = r3.translation_system(), r3.TRANSLATION_KEYS
            user = "The user's text:\n" + case["prompt"]
        fields, tries = r3.ask(worker, "%s_%s_%s" % (args.writer, task, case["id"]), system, user, seed, keys)
        record = {"case": case, "writer": args.writer, "model": r3.MODELS[args.writer], "task": task,
                  "engine": "h3_llm_worker", "tries": tries, "quoted": quoted}
        if fields is None:
            record.update(prompt=None, failed=["no_json"])
        elif task == "image":
            cleaned = dict(fields, expanded_caption=template_eval.clean_quotes(fields["expanded_caption"], quoted))
            record.update(fields=fields, cleaned=cleaned,
                          cleanups=["quotes_normalized"] if cleaned != fields else [],
                          prompt=cleaned["expanded_caption"], failed=template_eval.check_image(cleaned, quoted))
        elif task == "video":
            cleaned = dict(fields, integrated_multimodal_description=template_eval.clean_quotes(
                fields["integrated_multimodal_description"], quoted, '"%s"'))
            record.update(fields=fields, cleaned=cleaned,
                          cleanups=["quotes_normalized"] if cleaned != fields else [],
                          prompt=enhance.assemble(case, cleaned), failed=enhance.check(case, "standard", cleaned))
        else:
            failed = template_eval.check_translation(fields, quoted)
            if "<Picture 1>" not in fields["english"]:
                failed.append("picture_tag_lost")
            record.update(fields=fields, prompt=fields["english"], failed=failed)
        save(path, record)
        print("%s %s %-9s %s %s" % (time.strftime("%H:%M:%S"), case["id"], task,
                                     "%.0f s" % sum(t["seconds"] for t in tries),
                                     ",".join(record["failed"]) or "all checks passed"), flush=True)
    print("exit:", worker.close(), flush=True)


def written(writer, task, case):
    if writer == "original":
        return case["prompt"]
    if writer == "claude":
        if task == "video":
            with open(os.path.join(P0_TEXT, case["id"] + "_standard.json")) as handle:
                return json.load(handle)["prompt"]
        return case["claude"]
    if writer == "english-4b":
        writer, task = "4b", "translate"
    path = text_path(writer, task, case["id"])
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle).get("prompt")


# Stems: p01_w4b_rstandard_s21, e01_wclaude_r9b, frame_i01, i01_w4b_r2b
def t2i_stem(case, writer, reader, seed):
    return "%s_w%s_r%s_s%s" % (case["id"], writer, reader, seed[-2:])


def jobs(part):
    if part == "t2i":
        for seed in SEEDS:
            for case in T2I:
                for writer in T2I_WRITERS:
                    for reader, encoder in T2I_READERS:
                        body = {"kind": "image", "prompt": written(writer, "image", case), "image_size": PICTURE_SIZE,
                                "seed": seed, "count": 1, "text_encoder": encoder}
                        yield "t2i", t2i_stem(case, writer, reader, seed), body, {"writer": writer, "reader": reader}
    elif part == "edit":
        for case in EDITS:
            source = os.path.join(BASE, "gen", "t2i", t2i_stem({"id": case["source"]}, *EDIT_SOURCE) + ".png")
            for writer in EDIT_WRITERS:
                for reader, encoder in EDIT_READERS:
                    body = {"kind": "image", "prompt": written(writer, "edit", case), "image_size": PICTURE_SIZE,
                            "seed": SEEDS[0], "count": 1, "text_encoder": encoder, "references": [source]}
                    yield "edit", "%s_w%s_r%s" % (case["id"], writer, reader), body, {"writer": writer, "reader": reader}
    elif part == "frames":
        for case_id, prompt in FRAMES.items():
            body = {"kind": "image", "prompt": prompt, "image_size": PICTURE_SIZE, "seed": SEEDS[0], "count": 1,
                    "text_encoder": "standard"}
            yield "frames", "frame_" + case_id, body, {"writer": "claude", "reader": "standard"}
    elif part == "i2v":
        for case in i2v_cases():
            frame = os.path.join(BASE, "gen", "frames", "frame_%s.png" % case["id"])
            for writer in I2V_WRITERS:
                for reader, encoder in I2V_READERS:
                    prompt = written(writer, "video", case)
                    body = r2.request_body(case, encoder, prompt) | {"seed": VIDEO_SEED, "first_frame_path": frame}
                    yield "i2v", "%s_w%s_r%s" % (case["id"], writer, reader), body, {"writer": writer, "reader": reader}


def newest(port, key, before):
    _, project = r2.call(port, "GET", "/api/project")
    items = [v for v in project.get(key, []) if v.get("file") not in before]
    return items[-1] if items else {}


def generate_one(args, part, stem, body, meta):
    out_dir = os.path.join(BASE, "gen", part)
    os.makedirs(out_dir, exist_ok=True)
    extension = ".mp4" if part == "i2v" else ".png"
    output, record_path = os.path.join(out_dir, stem + extension), os.path.join(out_dir, stem + ".json")
    if os.path.exists(output) and os.path.exists(record_path) and not args.redo:
        return "kept"
    if not body.get("prompt"):
        return "refused: no prompt written"
    for path in body.get("references", []) + [body.get("first_frame_path")]:
        if path and not os.path.exists(path):
            return "refused: %s is not made yet" % os.path.basename(path)
    key = "videos" if part == "i2v" else "images"
    _, project = r2.call(args.port, "GET", "/api/project")
    before = {v.get("file") for v in project.get(key, [])}
    body = dict(body, client_request_id="r5-%s-%s" % (stem, uuid.uuid4().hex[:6]))
    swap_before = r2.swap_used()
    started = time.time()
    status, reply = r2.call(args.port, "POST", "/api/generate", body)
    if status != 202:
        return "refused: %s %s" % (status, json.dumps(reply, ensure_ascii=False)[:300])
    job_id = reply["job_id"]
    while True:
        time.sleep(3)
        status, job = r2.call(args.port, "GET", "/api/jobs/" + job_id)
        if status == 200 and job.get("state") in ("completed", "failed", "cancelled", "interrupted"):
            break
    wall = time.time() - started
    if job.get("state") != "completed":
        return "failed: %s %s" % (job.get("state"), job.get("message"))
    made = newest(args.port, key, before)
    result = job.get("result")
    if isinstance(result, list):
        result = result[0] if result else None
    source = result if isinstance(result, str) and os.path.exists(result) else made.get("path")
    if not source or not os.path.exists(source):
        return "failed: the result was not found (%s)" % json.dumps(job, ensure_ascii=False)[:300]
    shutil.copyfile(source, output)
    _, caps = r2.call(args.port, "GET", "/api/capabilities")
    seconds = made.get("generation_seconds")
    save(record_path, {"part": part, "stem": stem, **meta, "request": body, "job": job, "project_file": made.get("file"),
                       "seed": made.get("seed"), "generation_seconds": seconds, "wall_seconds": round(wall, 1),
                       "swap_used_before": swap_before, "swap_used_after": r2.swap_used(),
                       "build": (caps or {}).get("build"), "app_version": (caps or {}).get("app_version"),
                       "image_model": (caps or {}).get("image_model")})
    return "made in %.0f s" % (seconds or wall)


def open_project(port):
    folder = os.path.join(BASE, "project", "prompt-r5")
    _, project = r2.call(port, "GET", "/api/project")
    if os.path.realpath(project.get("path") or "") == os.path.realpath(folder):
        return folder
    if os.path.isdir(folder):
        status, answer = r2.call(port, "POST", "/api/project/open", {"path": folder})
    else:
        os.makedirs(os.path.dirname(folder), exist_ok=True)
        status, answer = r2.call(port, "POST", "/api/project/new", {"name": "prompt-r5", "directory": os.path.dirname(folder)})
    _, project = r2.call(port, "GET", "/api/project")
    if os.path.realpath(project.get("path") or "") != os.path.realpath(folder):
        sys.exit("could not open the comparison's project: %s %s" % (status, answer))
    return folder


def command_check(args):
    r2.ready(args.port)
    open_project(args.port)
    refused = 0
    for part, stem, body, _ in jobs("i2v"):
        if not body.get("prompt"):
            print("NO   %s no prompt written" % stem)
            refused += 1
            continue
        status, reply = r2.call(args.port, "POST", "/api/validate", body)
        reply = reply if isinstance(reply, dict) else {"error": reply}
        ok = status == 200 and reply.get("valid") is True
        refused += 0 if ok else 1
        detail = "" if ok else json.dumps({k: reply.get(k) for k in ("problems", "error")}, ensure_ascii=False)[:400]
        print("%-4s %s %s" % ("ok" if ok else "NO", stem, detail), flush=True)
    for part in ("t2i", "edit"):
        missing = [stem for _, stem, body, _ in jobs(part) if not body.get("prompt")]
        print("%s: %s" % (part, "every prompt written" if not missing else "no prompt for " + ", ".join(missing)))
        refused += len(missing)
    sys.exit(1 if refused else 0)


def command_run(args):
    r2.ready(args.port)
    open_project(args.port)
    todo = list(jobs(args.part))
    for number, (part, stem, body, meta) in enumerate(todo, 1):
        outcome = generate_one(args, part, stem, body, meta)
        print("%s %2d/%d %-28s %s" % (time.strftime("%H:%M:%S"), number, len(todo), stem, outcome), flush=True)
        write_index()
        if outcome.startswith(("failed", "refused")) and not args.keep_going:
            sys.exit(1)


def cell(part, stem):
    extension = ".mp4" if part == "i2v" else ".png"
    record = os.path.join(BASE, "gen", part, stem + ".json")
    if not os.path.exists(record):
        return "<td></td>"
    with open(record) as handle:
        seconds = json.load(handle).get("generation_seconds") or 0
    src = "%s/%s%s" % (part, stem, extension)
    media = ('<video src="%s" controls preload="metadata" width="320"></video>' % src if part == "i2v"
             else '<a href="%s"><img src="%s" width="320"></a>' % (src, src))
    return '<td>%s<div class="t">%s %.0f s</div></td>' % (media, stem, seconds)


def write_index():
    rows = ["<h2>t2i</h2><table>"]
    for case in T2I:
        rows.append('<tr><th colspan="9" class="c">%s — %s</th></tr>' % (case["id"], html.escape(case["prompt"])))
        for writer in T2I_WRITERS:
            for seed in SEEDS:
                rows.append("<tr><th>writer %s<br>seed %s</th>%s</tr>" % (writer, seed[-2:], "".join(
                    cell("t2i", t2i_stem(case, writer, reader, seed)) for reader, _ in T2I_READERS)))
    rows.append("</table><h2>edit</h2><table>")
    for case in EDITS:
        rows.append('<tr><th colspan="5" class="c">%s — %s (from %s)</th></tr>%s' % (
            case["id"], html.escape(case["prompt"]), case["source"],
            "<tr><th>source</th>%s</tr>" % cell("t2i", t2i_stem({"id": case["source"]}, *EDIT_SOURCE))))
        for writer in EDIT_WRITERS:
            rows.append("<tr><th>writer %s</th>%s</tr>" % (writer, "".join(
                cell("edit", "%s_w%s_r%s" % (case["id"], writer, reader)) for reader, _ in EDIT_READERS)))
    rows.append("</table><h2>i2v</h2><table>")
    for case in i2v_cases():
        rows.append('<tr><th colspan="5" class="c">%s — %s</th></tr><tr><th>first frame</th>%s</tr>' % (
            case["id"], html.escape(case["prompt"]), cell("frames", "frame_" + case["id"])))
        for writer in I2V_WRITERS:
            rows.append("<tr><th>writer %s</th>%s</tr>" % (writer, "".join(
                cell("i2v", "%s_w%s_r%s" % (case["id"], writer, reader)) for reader, _ in I2V_READERS)))
    rows.append("</table>")
    os.makedirs(os.path.join(BASE, "gen"), exist_ok=True)
    with open(os.path.join(BASE, "gen", "index.html"), "w") as handle:
        handle.write("<!doctype html><meta charset=utf-8><title>R5 pictures and edits</title><style>"
                     "body{font:13px system-ui;margin:16px}td,th{vertical-align:top;padding:4px}"
                     "th{text-align:left}.c{padding-top:16px;font-size:15px}.t{color:#777}</style>"
                     "<p>Columns are readers: t2i %s; edit %s; i2v %s.</p>%s"
                     % (", ".join(r for r, _ in T2I_READERS), ", ".join(r for r, _ in EDIT_READERS),
                        ", ".join(r for r, _ in I2V_READERS), "".join(rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["write", "check", "run", "index"])
    parser.add_argument("--writer", choices=sorted(r3.MODELS))
    parser.add_argument("--part", choices=["t2i", "edit", "frames", "i2v"])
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
        if not args.part:
            parser.error("run needs --part")
        command_run(args)
    else:
        write_index()


if __name__ == "__main__":
    main()
