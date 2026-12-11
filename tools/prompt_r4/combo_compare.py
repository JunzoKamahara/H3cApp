#!/usr/bin/env python3
"""R4 of docs/plans/PROMPT_PLAN.ja.md (12.4): writer and reader together, over several seeds.

R3's prompts written by the 4B and the 2B (the helper's own writers, level
"standard") are each read by the standard text encoder, the 4B and the 2B, so
writer and reader cross: whether a writer does better when the same LLM reads
its prompt can be seen against the other reader. Three cases (t04 screen text,
t06 and t10 dialogue) and three generation seeds; the writers' texts are fixed
(R3's), so only the reader and the seed change. The 4B with four layers reads
the 4B's t10 as well (R2 heard it say "Bon appetit" properly).

    python3 tools/prompt_r4/combo_compare.py check   # validate every request, generate nothing
    python3 tools/prompt_r4/combo_compare.py run     # generate what is not made yet, seed by seed
    python3 tools/prompt_r4/combo_compare.py index   # rewrite index.html

R3's videos with the standard reader and seed 20261121 are this comparison's
cells for that seed; they are copied after checking that the request matches.
Needs a running H3cApp built from this repository (api_version 3 or later)
whose light text encoders are set up, and generates in its own project. The
API token is read from H3cApp's file for every request and goes nowhere else.
Videos and records go to ~/H3cApp-models/prompt-r4/gen/ (not into Git).
Standard library only.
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
sys.path.insert(0, os.path.join(REPO, "tools/prompt_r2"))
import reader_compare as r2  # noqa: E402

BASE = os.path.expanduser("~/H3cApp-models/prompt-r4")
R3 = os.path.expanduser("~/H3cApp-models/prompt-r3")
CASES = "t04,t06,t10"
SEEDS = ["20261121", "20261122", "20261123"]
WRITERS = ["4b", "2b"]
READERS = [("standard", "standard"), ("4b", "qwen3vl-4b"), ("2b", "qwen3vl-2b")]
# Extra cells: (writer, reader name, text_encoder, cases)
EXTRA = [("4b", "4b4layer", "qwen3vl-4b-4layer", ["t10"])]


def conditions(case_id):
    for writer in WRITERS:
        for reader, encoder in READERS:
            yield writer, reader, encoder
    for writer, reader, encoder, cases in EXTRA:
        if case_id in cases:
            yield writer, reader, encoder


def prompt_for(case, writer):
    with open(os.path.join(R3, "text", writer, "%s_video.json" % case["id"]), encoding="utf-8") as handle:
        return json.load(handle)["prompt"]


def request_body(case, encoder, prompt, seed):
    return r2.request_body(case, encoder, prompt) | {"seed": seed}


def stem_for(case, writer, reader, seed):
    return "%s_w%s_r%s_s%s" % (case["id"], writer, reader, seed[-2:])


def jobs(cases, seeds):
    """Seed by seed, so every cell has its second seed before any has its third."""
    for seed in seeds:
        for case in cases:
            for writer, reader, encoder in conditions(case["id"]):
                yield seed, case, writer, reader, encoder, prompt_for(case, writer)


def reuse_r3(out_dir, case, writer, seed, prompt):
    """R3 made the writer's prompt with the standard reader and the first seed: its video is this cell."""
    stem = stem_for(case, writer, "standard", seed)
    if os.path.exists(os.path.join(out_dir, stem + ".mp4")):
        return "kept"
    source = os.path.join(R3, "gen", "%s_%s" % (case["id"], writer))
    with open(source + ".json") as handle:
        record = json.load(handle)
    expected = request_body(case, "standard", prompt, seed)
    if record["request"] != expected | {"client_request_id": record["request"].get("client_request_id")}:
        return "refused: R3's request differs from this comparison's settings"
    shutil.copyfile(source + ".mp4", os.path.join(out_dir, stem + ".mp4"))
    record.update({"reused_from": source + ".mp4", "condition": stem, "writer": writer, "reader": "standard"})
    with open(os.path.join(out_dir, stem + ".json"), "w") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=1)
    return "reused from R3"


def generate_one(args, out_dir, case, writer, reader, encoder, prompt, seed):
    stem = stem_for(case, writer, reader, seed)
    video, record = os.path.join(out_dir, stem + ".mp4"), os.path.join(out_dir, stem + ".json")
    if os.path.exists(video) and os.path.exists(record) and not args.redo:
        return "kept"
    body = request_body(case, encoder, prompt, seed)
    body["client_request_id"] = "r4-%s-%s" % (stem, uuid.uuid4().hex[:6])
    swap_before = r2.swap_used()
    started = time.time()
    status, reply = r2.call(args.port, "POST", "/api/generate", body)
    if status != 202:
        return "refused: %s %s" % (status, json.dumps(reply, ensure_ascii=False)[:300])
    job_id = reply["job_id"]
    while True:
        time.sleep(5)
        status, job = r2.call(args.port, "GET", "/api/jobs/" + job_id)
        if status == 200 and job.get("state") in ("completed", "failed", "cancelled", "interrupted"):
            break
    wall = time.time() - started
    if job.get("state") != "completed" or not job.get("result"):
        return "failed: %s %s" % (job.get("state"), job.get("message"))
    _, project = r2.call(args.port, "GET", "/api/project")
    made = next((v for v in project.get("videos", [])
                 if os.path.realpath(v.get("path", "")) == os.path.realpath(job["result"])), {})
    shutil.copyfile(job["result"], video)
    _, caps = r2.call(args.port, "GET", "/api/capabilities")
    with open(record, "w") as handle:
        json.dump({"case": case, "condition": stem, "writer": writer, "reader": reader, "text_encoder": encoder,
                   "prompt": prompt, "request": body, "job": job, "project_video": made.get("file"),
                   "seed": made.get("seed"), "generation_seconds": made.get("generation_seconds"),
                   "wall_seconds": round(wall, 1), "swap_used_before": swap_before,
                   "swap_used_after": r2.swap_used(), "build": (caps or {}).get("build"),
                   "app_version": (caps or {}).get("app_version")},
                  handle, ensure_ascii=False, indent=1)
    return "made in %.0f s" % (made.get("generation_seconds") or wall)


def open_project(port):
    folder = os.path.join(BASE, "project", "prompt-r4")
    _, project = r2.call(port, "GET", "/api/project")
    if os.path.realpath(project.get("path") or "") == os.path.realpath(folder):
        return folder
    if os.path.isdir(folder):
        status, answer = r2.call(port, "POST", "/api/project/open", {"path": folder})
    else:
        os.makedirs(os.path.dirname(folder), exist_ok=True)
        status, answer = r2.call(port, "POST", "/api/project/new", {"name": "prompt-r4", "directory": os.path.dirname(folder)})
    _, project = r2.call(port, "GET", "/api/project")
    if os.path.realpath(project.get("path") or "") != os.path.realpath(folder):
        sys.exit("could not open the comparison's project: %s %s" % (status, answer))
    return folder


def selected(args):
    cases = r2.load_cases(args.cases or CASES)
    seeds = args.seeds.split(",") if args.seeds else SEEDS
    return cases, seeds


def command_check(args):
    r2.ready(args.port)
    open_project(args.port)
    refused = 0
    for seed, case, writer, reader, encoder, prompt in jobs(*selected(args)):
        status, reply = r2.call(args.port, "POST", "/api/validate", request_body(case, encoder, prompt, seed))
        reply = reply if isinstance(reply, dict) else {"error": reply}
        ok = status == 200 and reply.get("valid") is True
        refused += 0 if ok else 1
        memory = reply.get("memory")
        memory = memory.get("verdict") if isinstance(memory, dict) else memory
        detail = ("memory %s" % memory) if ok else json.dumps(
            {k: reply.get(k) for k in ("problems", "error")}, ensure_ascii=False)[:400]
        print("%-4s %s" % ("ok" if ok else "NO", stem_for(case, writer, reader, seed)), detail, flush=True)
    print("%d refused" % refused if refused else "every request validated")
    sys.exit(1 if refused else 0)


def command_run(args):
    r2.ready(args.port)
    open_project(args.port)
    out_dir = os.path.join(BASE, "gen")
    os.makedirs(out_dir, exist_ok=True)
    todo = list(jobs(*selected(args)))
    for number, (seed, case, writer, reader, encoder, prompt) in enumerate(todo, 1):
        if reader == "standard" and seed == r2.SEED:
            outcome = reuse_r3(out_dir, case, writer, seed, prompt)
        else:
            outcome = generate_one(args, out_dir, case, writer, reader, encoder, prompt, seed)
        print("%s %2d/%d %-24s %s" % (time.strftime("%H:%M:%S"), number, len(todo),
                                       stem_for(case, writer, reader, seed), outcome), flush=True)
        write_index(out_dir)
        if outcome.startswith(("failed", "refused")) and not args.keep_going:
            sys.exit(1)


def write_index(out_dir):
    rows = []
    for case in r2.load_cases(CASES):
        rows.append('<tr><th colspan="%d" class="c">%s — %s</th></tr>' % (len(SEEDS) + 1, case["id"], html.escape(case["prompt"])))
        for writer, reader, _ in conditions(case["id"]):
            cells = []
            for seed in SEEDS:
                stem = stem_for(case, writer, reader, seed)
                path = os.path.join(out_dir, stem + ".json")
                if os.path.exists(path):
                    with open(path) as handle:
                        record = json.load(handle)
                    cells.append('<td><video src="%s.mp4" controls preload="metadata" width="320"></video>'
                                 '<div class="t">%.0f s</div></td>' % (stem, record.get("generation_seconds") or 0))
                else:
                    cells.append("<td></td>")
            rows.append("<tr><th>writer %s<br>reader %s</th>%s</tr>" % (writer, reader, "".join(cells)))
    with open(os.path.join(out_dir, "index.html"), "w") as handle:
        handle.write("<!doctype html><meta charset=utf-8><title>R4 writer and reader</title><style>"
                     "body{font:13px system-ui;margin:16px}td,th{vertical-align:top;padding:4px}"
                     "th{text-align:left}.c{padding-top:16px;font-size:15px}.t{color:#777}</style>"
                     "<p>R3's 4B and 2B prompts, each read by several text encoders; %s, %d steps.</p>"
                     "<table><tr><th></th>%s</tr>%s</table>"
                     % (r2.SIZE, r2.STEPS, "".join("<th>seed %s</th>" % s for s in SEEDS), "".join(rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["check", "run", "index"])
    parser.add_argument("--port", type=int, default=8420)
    parser.add_argument("--cases", help="comma-separated case ids (default: %s)" % CASES)
    parser.add_argument("--seeds", help="comma-separated seeds (default: %s)" % ",".join(SEEDS))
    parser.add_argument("--redo", action="store_true", help="make again what is already made")
    parser.add_argument("--keep-going", action="store_true", help="go on after a failure")
    args = parser.parse_args()
    if args.command == "check":
        command_check(args)
    elif args.command == "run":
        command_run(args)
    else:
        write_index(os.path.join(BASE, "gen"))


if __name__ == "__main__":
    main()
