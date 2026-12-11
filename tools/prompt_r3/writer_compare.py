#!/usr/bin/env python3
"""R3 of docs/plans/PROMPT_PLAN.ja.md (12.4): the writer's effect.

The reader is fixed (H3cApp's standard text encoder) and so are the model,
seed, size, steps and speed, as in R2; only the prompt differs, by who wrote
it: the user's Japanese as it is, H3 Prompt Studio's English translation
(4B, translate-only), phase 0's Claude "standard" (reused from R2, which made
it with these same settings), and the app's own writers, the 4B and the 2B,
at "standard".

    python3 tools/prompt_r3/writer_compare.py write --writer 4b   # the 4B's prompts and translations (native worker)
    python3 tools/prompt_r3/writer_compare.py write --writer 2b
    python3 tools/prompt_r3/writer_compare.py check   # validate every request, generate nothing
    python3 tools/prompt_r3/writer_compare.py run     # generate what is not made yet, case by case
    python3 tools/prompt_r3/writer_compare.py index   # rewrite index.html

"write" runs the helper's worker (h3_llm_worker) as the app does: the app's
own instruction files, the reply rule, one retry with the next seed when the
reply is not JSON, the app's cleanups (alignment line, quotes) and its
assembly; the checks are phase 0's (enhance.check) and A.12's for the
translation. It takes the GPU lock, so H3cApp must not be generating.
"run" needs a running H3cApp built from this repository (api_version 3 or
later). Texts, videos and records go to ~/H3cApp-models/prompt-r3/ (not into
Git); the API token is read from H3cApp's file per request and goes nowhere
else. Standard library only.
"""
import argparse
import html
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for folder in ("prompt_phase0", "prompt_l2", "prompt_h1", "prompt_r2"):
    sys.path.insert(0, os.path.join(HERE, "..", folder))
import enhance  # noqa: E402
import reader_compare as r2  # noqa: E402
import template_eval  # noqa: E402
from worker_run import Worker  # noqa: E402

RESOURCES = os.path.join(REPO, "native/PromptStudio/Sources/StudioCore/Resources")
BASE = os.path.expanduser("~/H3cApp-models/prompt-r3")
R2_GEN = os.path.expanduser("~/H3cApp-models/prompt-r2/gen")
WORKER = os.path.expanduser("~/H3cApp-models/prompt-h6/build/bin/h3_llm_worker")
ENCODERS = os.path.expanduser("~/H3cApp-models/prompt-r2/TextEncoders")
MODELS = {"4b": "Qwen3-VL-4B-Instruct", "2b": "Qwen3-VL-2B-Instruct"}
VIDEO_KEYS = ["integrated_multimodal_description", "overall_soundscape", "non_diegetic_music", "summary_ja"]
TRANSLATION_KEYS = ["english", "summary_ja"]
WRITER_SEED = 20261204
READER = "standard"
# name, where the prompt comes from
CONDITIONS = [("original", "the user's text"), ("english-4b", "4B, translate-only"),
              ("claude", "phase 0 Claude standard (R2's video)"), ("4b", "4B standard"), ("2b", "2B standard")]


def video_system():
    base = open(os.path.join(RESOURCES, "video_short_instruction.md"), encoding="utf-8").read().rstrip()
    addendum = open(os.path.join(RESOURCES, "video_addendum.md"), encoding="utf-8").read()
    return base + "\n\n" + addendum + template_eval.reply_rule(VIDEO_KEYS)


def translation_system():
    return (open(os.path.join(RESOURCES, "translate_instruction.md"), encoding="utf-8").read()
            + template_eval.reply_rule(TRANSLATION_KEYS))


def text_path(writer, task, case_id):
    return os.path.join(BASE, "text", writer, "%s_%s.json" % (case_id, task))


def ask(worker, request_id, system, user, seed, keys):
    """One request, and the app's one retry with the next seed when the reply is not JSON."""
    tries = []
    for attempt in range(2):
        began = time.time()
        worker.send({"type": "generate", "id": "%s-%d" % (request_id, attempt), "system": system, "user": user,
                     "max_new": 1536, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": seed + attempt})
        result, _ = worker.until("result", "%s-%d" % (request_id, attempt))
        tries.append({"seed": seed + attempt, "seconds": round(time.time() - began, 2),
                      **{k: result.get(k) for k in ("event", "stop", "tokens", "prompt_tokens", "text", "message")}})
        if result["event"] == "result" and result.get("stop") != "cancel":
            fields = template_eval.parse(result.get("text", ""), keys)
            if fields is not None:
                return fields, tries
    return None, tries


def command_write(args):
    model_dir = os.path.join(ENCODERS, MODELS[args.writer])
    worker = Worker(WORKER, model_dir, 4096)
    print("ready:", {k: worker.ready.get(k) for k in ("event", "model", "wall_to_ready")}, flush=True)
    tasks = [("video", video_system(), VIDEO_KEYS)]
    if args.writer == "4b":
        tasks.append(("translate", translation_system(), TRANSLATION_KEYS))
    for index, case in enumerate(r2.load_cases(args.cases), 1):
        quoted = template_eval.spans(case["prompt"])
        for task, system, keys in tasks:
            path = text_path(args.writer, task, case["id"])
            if os.path.exists(path) and not args.redo:
                continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if task == "video":
                user = enhance.user_text(case, "standard")
            else:
                user = "The user's text:\n" + case["prompt"]
            seed = WRITER_SEED + 10 * index + (5 if task == "translate" else 0)
            fields, tries = ask(worker, "%s_%s_%s" % (args.writer, task, case["id"]), system, user, seed, keys)
            record = {"case": case, "writer": args.writer, "model": MODELS[args.writer], "task": task,
                      "engine": "h3_llm_worker", "tries": tries, "quoted": quoted}
            if fields is None:
                record.update(prompt=None, failed=["no_json"])
            elif task == "video":
                cleanups = []
                cleaned = dict(fields)
                cleaned["integrated_multimodal_description"] = template_eval.clean_quotes(
                    fields["integrated_multimodal_description"], quoted, '"%s"')
                if cleaned != fields:
                    cleanups.append("quotes_normalized")
                record.update(fields=fields, cleaned=cleaned, cleanups=cleanups,
                              prompt=enhance.assemble(case, cleaned),
                              failed=enhance.check(case, "standard", cleaned))
            else:
                record.update(fields=fields, prompt=fields["english"],
                              failed=template_eval.check_translation(fields, quoted))
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(record, handle, ensure_ascii=False, indent=1)
            print("%s %s %-9s %s %s" % (time.strftime("%H:%M:%S"), case["id"], task,
                                         "%.0f s" % sum(t["seconds"] for t in tries),
                                         ",".join(record["failed"]) or "all checks passed"), flush=True)
    print("exit:", worker.close(), flush=True)


def prompt_for(case, name):
    if name == "original":
        return case["prompt"]
    if name == "claude":
        return r2.prompt_for(case, "as-written")
    writer, task = ("4b", "translate") if name == "english-4b" else (name, "video")
    path = text_path(writer, task, case["id"])
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle).get("prompt")


def jobs(cases, conditions):
    for case in cases:
        for name, _ in CONDITIONS:
            if conditions and name not in conditions.split(","):
                continue
            yield case, name, prompt_for(case, name)


def reuse_claude(out_dir, case):
    """R2 made the Claude prompt with the standard reader and these settings: its video is this cell."""
    stem = "%s_claude" % case["id"]
    if os.path.exists(os.path.join(out_dir, stem + ".mp4")):
        return "kept"
    source = os.path.join(R2_GEN, "%s_standard" % case["id"])
    with open(source + ".json") as handle:
        record = json.load(handle)
    if record["request"] != r2.request_body(case, READER, prompt_for(case, "claude")) | {
            "client_request_id": record["request"].get("client_request_id")}:
        return "refused: R2's request differs from this comparison's settings"
    shutil.copyfile(source + ".mp4", os.path.join(out_dir, stem + ".mp4"))
    record["reused_from"] = source + ".mp4"
    record["condition"] = "claude"
    with open(os.path.join(out_dir, stem + ".json"), "w") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=1)
    return "reused from R2"


def command_check(args):
    r2.ready(args.port)
    open_project(args.port)
    refused = 0
    for case, name, prompt in jobs(r2.load_cases(args.cases), args.conditions):
        if name == "claude":
            continue
        if not prompt:
            print("NO   %s %-11s no prompt written" % (case["id"], name))
            refused += 1
            continue
        status, reply = r2.call(args.port, "POST", "/api/validate", r2.request_body(case, READER, prompt))
        reply = reply if isinstance(reply, dict) else {"error": reply}
        ok = status == 200 and reply.get("valid") is True
        refused += 0 if ok else 1
        memory = reply.get("memory")
        memory = memory.get("verdict") if isinstance(memory, dict) else memory
        detail = ("memory %s" % memory) if ok else json.dumps(
            {k: reply.get(k) for k in ("problems", "error")}, ensure_ascii=False)[:400]
        print("%-4s %s %-11s %s" % ("ok" if ok else "NO", case["id"], name, detail), flush=True)
    print("%d refused" % refused if refused else "every request validated")
    sys.exit(1 if refused else 0)


def open_project(port):
    folder = os.path.join(BASE, "project", "prompt-r3")
    _, project = r2.call(port, "GET", "/api/project")
    if os.path.realpath(project.get("path") or "") == os.path.realpath(folder):
        return folder
    if os.path.isdir(folder):
        status, answer = r2.call(port, "POST", "/api/project/open", {"path": folder})
    else:
        os.makedirs(os.path.dirname(folder), exist_ok=True)
        status, answer = r2.call(port, "POST", "/api/project/new", {"name": "prompt-r3", "directory": os.path.dirname(folder)})
    _, project = r2.call(port, "GET", "/api/project")
    if os.path.realpath(project.get("path") or "") != os.path.realpath(folder):
        sys.exit("could not open the comparison's project: %s %s" % (status, answer))
    return folder


def command_run(args):
    r2.ready(args.port)
    open_project(args.port)
    out_dir = os.path.join(BASE, "gen")
    os.makedirs(out_dir, exist_ok=True)
    todo = list(jobs(r2.load_cases(args.cases), args.conditions))
    for number, (case, name, prompt) in enumerate(todo, 1):
        if name == "claude":
            outcome = reuse_claude(out_dir, case)
        elif not prompt:
            outcome = "refused: no prompt written"
        else:
            outcome = r2.generate_one(args, out_dir, case, name, READER, "as-written", prompt)
        print("%s %2d/%d %s %-11s %s" % (time.strftime("%H:%M:%S"), number, len(todo), case["id"], name, outcome),
              flush=True)
        write_index(out_dir)
        if outcome.startswith(("failed", "refused")) and not args.keep_going:
            sys.exit(1)


def write_index(out_dir):
    rows = []
    for case in r2.load_cases(None):
        cells = []
        for name, _ in CONDITIONS:
            stem = "%s_%s" % (case["id"], name)
            path = os.path.join(out_dir, stem + ".json")
            prompt = prompt_for(case, name) or ""
            if os.path.exists(path):
                with open(path) as handle:
                    record = json.load(handle)
                cells.append('<td><video src="%s.mp4" controls preload="metadata" width="336"></video>'
                             '<div class="t">%.0f s</div><details><summary>prompt</summary><pre>%s</pre></details></td>'
                             % (stem, record.get("generation_seconds") or 0, html.escape(prompt)))
            else:
                cells.append("<td></td>")
        rows.append("<tr><th>%s<div class=\"p\">%s</div></th>%s</tr>"
                    % (case["id"], html.escape(case["prompt"]), "".join(cells)))
    with open(os.path.join(out_dir, "index.html"), "w") as handle:
        handle.write("<!doctype html><meta charset=utf-8><title>R3 writer comparison</title><style>"
                     "body{font:13px system-ui;margin:16px}td,th{vertical-align:top;padding:4px}"
                     "th{text-align:left;max-width:180px}.p{font-weight:normal;color:#555}.t{color:#777}"
                     "pre{white-space:pre-wrap;max-width:336px;font-size:11px}</style>"
                     "<p>Standard text encoder, seed %s, %s, %d steps; only the writer differs.</p>"
                     "<table><tr><th></th>%s</tr>%s</table>"
                     % (r2.SEED, r2.SIZE, r2.STEPS, "".join("<th>%s<div class=p>%s</div></th>" % c for c in CONDITIONS),
                        "".join(rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["write", "check", "run", "index"])
    parser.add_argument("--writer", choices=sorted(MODELS), help="for write")
    parser.add_argument("--port", type=int, default=8420)
    parser.add_argument("--cases", help="comma-separated case ids (default: the ten t2va cases)")
    parser.add_argument("--conditions", help="comma-separated condition names (default: all)")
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
        write_index(os.path.join(BASE, "gen"))


if __name__ == "__main__":
    main()
