#!/usr/bin/env python3
"""Phase 0 of docs/plans/PROMPT_PLAN.ja.md, the generation stage.

Generates each case with the running H3cApp (POST /api/generate), once from
the user's text as typed and once from each enhanced prompt that enhance.py
wrote, with the model, seed, size and steps fixed, and lays the videos side by
side in index.html for a person to compare.

    python3 tools/prompt_phase0/generate.py run --modes t2va
    python3 tools/prompt_phase0/generate.py index

Needs H3cApp running with its API on (全体設定 > API). The API token is read
from the app's own file for every request and goes nowhere else. Python 3.9,
standard library only.
"""

import argparse
import html
import json
import os
import plistlib
import shutil
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.expanduser("~/H3cApp-models/prompt-p0")
API = "http://127.0.0.1:8420"
TOKEN_FILE = os.path.expanduser("~/Library/Application Support/H3cApp/api-token")
APP = "/Applications/H3cApp.app"
CONDITIONS = ["raw", "minimal", "standard", "creative"]


def call(path, body=None, timeout=60):
    """One request to the app. Returns (status, parsed JSON or text)."""
    with open(TOKEN_FILE) as f:
        token = f.read().strip()
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        API + path, data=data,
        headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            try:
                return response.status, json.loads(raw)
            except ValueError:
                return response.status, raw.decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8", "replace")


def app_version():
    try:
        with open(os.path.join(APP, "Contents/Info.plist"), "rb") as f:
            info = plistlib.load(f)
        return "%s (%s)" % (info.get("CFBundleShortVersionString"), info.get("CFBundleVersion"))
    except OSError:
        return None


def active_model():
    status, models = call("/api/models")
    if status != 200:
        return None
    for model in models:
        if model.get("active"):
            return {"name": model.get("name"), "path": model.get("path")}
    return None


def open_project(directory, name):
    """The comparison's own project, so its videos stay out of the user's."""
    folder = os.path.join(directory, name)
    status, project = call("/api/project")
    if status == 200 and project.get("open") and os.path.realpath(project.get("path", "")) == os.path.realpath(folder):
        return folder
    if os.path.isdir(folder):
        status, answer = call("/api/project/open", {"path": folder})
    else:
        os.makedirs(directory, exist_ok=True)
        status, answer = call("/api/project/new", {"name": name, "directory": directory})
    if status != 200:
        sys.exit("could not open the project: %s %s" % (status, answer))
    status, project = call("/api/project")
    if status != 200 or os.path.realpath(project.get("path", "")) != os.path.realpath(folder):
        sys.exit("the app did not open %s (it has %s)" % (folder, project.get("path") if status == 200 else answer))
    return folder


def prompt_for(case, condition, text_dir):
    if condition == "raw":
        return case["prompt"], None
    path = os.path.join(text_dir, "%s_%s.json" % (case["id"], condition))
    with open(path) as f:
        written = json.load(f)
    return written["prompt"], written.get("failed_checks")


def wait_until_idle(poll):
    while True:
        status, state = call("/api/status")
        if status == 200 and not state.get("is_generating") and not state.get("upscaling_video"):
            return state
        time.sleep(poll)


def generate_one(case, condition, prompt, args, out_dir):
    name = "%s_%s" % (case["id"], condition)
    video = os.path.join(out_dir, name + ".mp4")
    record = os.path.join(out_dir, name + ".json")
    if os.path.exists(video) and os.path.exists(record) and not args.redo:
        return "kept"

    wait_until_idle(args.poll)
    status, before = call("/api/project")
    known = set(v["file"] for v in before.get("videos", [])) if status == 200 else set()

    body = {"prompt": prompt, "size_profile": args.size, "seconds": case["seconds"],
            "steps": args.steps, "seed": str(args.seed), "speed_mode": "quality", "loras": []}
    started = time.time()
    status, answer = call("/api/generate", body)
    if status != 202:
        return "refused: %s %s" % (status, answer)

    last = {}
    while True:
        time.sleep(args.poll)
        status, state = call("/api/status")
        if status != 200:
            continue
        last = state
        if not state.get("is_generating"):
            break
    wall = time.time() - started
    if last.get("error_message") or not last.get("result_available"):
        return "failed: %s" % (last.get("error_message") or "no result (cancelled?)")

    status, after = call("/api/project")
    new = [v for v in after.get("videos", []) if v["file"] not in known] if status == 200 else []
    if len(new) != 1:
        return "failed: expected one new video in the project, found %d" % len(new)
    made = new[0]
    shutil.copyfile(made["path"], video)
    with open(record, "w") as f:
        json.dump({
            "case": case, "condition": condition,
            "variant": None if condition == "raw" else args.variant,
            "prompt": prompt, "prompt_characters": len(prompt), "request": body,
            "project_video": made["file"], "seed": made.get("seed"),
            "generation_seconds": made.get("generation_seconds"), "wall_seconds": round(wall, 1),
            "completed_at": made.get("completed_at"),
            "app_version": app_version(), "model": active_model(),
        }, f, ensure_ascii=False, indent=1)
    return "made in %.0f s" % (made.get("generation_seconds") or wall)


def load_cases(args):
    with open(os.path.join(HERE, "cases.json")) as f:
        cases = json.load(f)["cases"]
    modes = args.modes.split(",")
    cases = [c for c in cases if c["mode"] in modes]
    if args.cases:
        wanted = args.cases.split(",")
        cases = [c for c in cases if c["id"] in wanted]
    return cases


def command_run(args):
    cases = load_cases(args)
    conditions = args.conditions.split(",")
    for case in cases:
        if case["mode"] != "t2va":
            sys.exit("%s needs input pictures; this script generates only t2va so far" % case["id"])
    out_dir = os.path.join(args.out, args.variant)
    text_dir = os.path.join(args.text, args.variant)
    os.makedirs(out_dir, exist_ok=True)

    status, state = call("/api/status")
    if status != 200:
        sys.exit("H3cApp's API did not answer: %s %s" % (status, state))
    if not str(state.get("engine_state", "")).startswith("ready"):
        sys.exit("the engine is not ready: %s" % state.get("engine_state"))
    open_project(args.project_directory, args.project_name)
    print("app %s, model %s, %s, %d steps, seed %s" % (
        app_version(), (active_model() or {}).get("name"), args.size, args.steps, args.seed), flush=True)

    total = len(cases) * len(conditions)
    done = 0
    for case in cases:
        for condition in conditions:
            done += 1
            prompt, failed = prompt_for(case, condition, text_dir)
            outcome = generate_one(case, condition, prompt, args, out_dir)
            print("%s  %2d/%d  %s %-8s  %s" % (
                time.strftime("%H:%M:%S"), done, total, case["id"], condition, outcome), flush=True)
            write_index(out_dir)
            if outcome.startswith("failed") or outcome.startswith("refused"):
                if args.stop_on_failure:
                    sys.exit(1)


def write_index(out_dir):
    with open(os.path.join(HERE, "cases.json")) as f:
        cases = json.load(f)["cases"]
    rows = []
    for case in cases:
        cells = []
        any_video = False
        for condition in CONDITIONS:
            name = "%s_%s" % (case["id"], condition)
            record_path = os.path.join(out_dir, name + ".json")
            if not os.path.exists(record_path):
                cells.append("<td class='none'>%s<br>—</td>" % condition)
                continue
            any_video = True
            with open(record_path) as f:
                record = json.load(f)
            cells.append(
                "<td><div class='c'>%s · %s s · %d 文字</div>"
                "<video src='%s.mp4' controls loop preload='metadata'></video>"
                "<details><summary>プロンプト</summary><pre>%s</pre></details></td>" % (
                    condition, ("%.0f" % record["generation_seconds"]) if record.get("generation_seconds") else "?",
                    record["prompt_characters"], html.escape(name), html.escape(record["prompt"])))
        if any_video:
            rows.append("<tr><th colspan='%d'>%s（%s、%d 秒）%s</th></tr><tr>%s</tr>" % (
                len(CONDITIONS), html.escape(case["id"]), html.escape(case["mode"]), case["seconds"],
                html.escape(case["prompt"]), "".join(cells)))
    page = """<!doctype html><meta charset="utf-8"><title>prompt-p0 生成比較</title>
<style>
body{font:14px -apple-system,sans-serif;margin:16px;background:#fff;color:#111}
@media (prefers-color-scheme: dark){body{background:#1c1c1e;color:#eee}}
table{border-collapse:collapse;width:100%%;table-layout:fixed}
th{text-align:left;padding:14px 4px 4px;font-weight:600}
td{vertical-align:top;padding:4px}
td.none{opacity:.5}
video{width:100%%;background:#000}
.c{font-size:12px;opacity:.8;margin-bottom:2px}
pre{white-space:pre-wrap;font:11px ui-monospace,monospace;margin:4px 0}
button{margin:0 8px 8px 0}
</style>
<h1>プロンプト拡張 フェーズ 0: 生成比較</h1>
<p>同じモデル・シード・大きさ・ステップで、原文（raw）と拡張した 3 レベルを並べたもの。</p>
<button onclick="document.querySelectorAll('video').forEach(v=>{v.currentTime=0;v.play()})">すべて再生</button>
<button onclick="document.querySelectorAll('video').forEach(v=>v.pause())">すべて停止</button>
<button onclick="document.querySelectorAll('video').forEach(v=>v.muted=!v.muted)">音の入/切</button>
<table>%s</table>
<script>
document.querySelectorAll('tr').forEach(function(row){
  var videos=row.querySelectorAll('video');
  videos.forEach(function(v){v.addEventListener('play',function(){
    videos.forEach(function(o){if(o!==v&&o.paused&&!v.dataset.solo){o.dataset.solo=1;o.currentTime=v.currentTime;o.muted=true;o.play();delete o.dataset.solo}})})})});
</script>
""" % "".join(rows)
    with open(os.path.join(out_dir, "index.html"), "w") as f:
        f.write(page)


def command_index(args):
    out_dir = os.path.join(args.out, args.variant)
    write_index(out_dir)
    print(os.path.join(out_dir, "index.html"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "index"])
    parser.add_argument("--out", default=os.path.join(BASE, "gen"))
    parser.add_argument("--text", default=os.path.join(BASE, "text"), help="where enhance.py wrote")
    parser.add_argument("--variant", default="full", help="which instruction's prompts to generate from")
    parser.add_argument("--modes", default="t2va")
    parser.add_argument("--cases", default="", help="comma-separated ids; all of the modes by default")
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--size", default="landscape-medium")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261121)
    parser.add_argument("--poll", type=float, default=5.0)
    parser.add_argument("--project-directory", default=os.path.join(BASE, "project"))
    parser.add_argument("--project-name", default="prompt-p0")
    parser.add_argument("--redo", action="store_true")
    parser.add_argument("--stop-on-failure", action="store_true")
    args = parser.parse_args()
    if args.command == "run":
        command_run(args)
    else:
        command_index(args)


if __name__ == "__main__":
    main()
