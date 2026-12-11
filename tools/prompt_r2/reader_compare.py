#!/usr/bin/env python3
"""R2 of docs/plans/PROMPT_PLAN.ja.md (12.4): the reader's effect.

The same adopted prompts (phase 0's Claude "standard", full instruction, all
checks passed) are generated with each text encoder of H3cApp - the standard
one and the light ones - with the model, seed, size, steps and speed fixed,
so only the reader differs. Japanese dialogue is also given to the 9B in
kana as a condition of its own (the 9B misreads kanji in dialogue).

    python3 tools/prompt_r2/reader_compare.py check   # validate every request, generate nothing
    python3 tools/prompt_r2/reader_compare.py run     # generate what is not made yet, case by case
    python3 tools/prompt_r2/reader_compare.py index   # rewrite index.html
    python3 tools/prompt_r2/reader_compare.py listen  # listen.html: dialogue cases, readers hidden

Needs a running H3cApp built from this repository (api_version 3 or later)
whose light text encoders are set up, and generates in its own project. The
API token is read from H3cApp's file for every request and goes nowhere else.
Videos and records go to ~/H3cApp-models/prompt-r2/gen/ (not into Git).
Standard library only.
"""
import argparse
import html
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CASES = os.path.join(REPO, "tools/prompt_phase0/cases.json")
TEXT = os.path.expanduser("~/H3cApp-models/prompt-p0/text/full")
BASE = os.path.expanduser("~/H3cApp-models/prompt-r2")
TOKEN = os.path.expanduser("~/Library/Application Support/H3cApp/api-token")

# (condition name, text_encoder, prompt variant)
CONDITIONS = [
    ("standard", "standard", "as-written"),
    ("4b", "qwen3vl-4b", "as-written"),
    ("4b-4layer", "qwen3vl-4b-4layer", "as-written"),
    ("2b", "qwen3vl-2b", "as-written"),
    ("9b-mlx4", "qwen3.5-9b-mlx4", "as-written"),
    ("9b-mlx4-kana", "qwen3.5-9b-mlx4", "kana"),
]
# The Japanese dialogue of the phase 0 cases, in kana (the same words).
KANA = {
    "熱いから気をつけてね": "あついから きをつけてね",
    "明日、転校するんだ": "あした、てんこうするんだ",
    "…知ってた": "…しってた",
}
SEED = "20261121"
SIZE = "landscape-medium"
STEPS = 20


def call(port, method, path, body=None, timeout=60):
    with open(TOKEN) as handle:
        token = handle.read().strip()
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=data, method=method,
                                     headers={"Authorization": "Bearer " + token,
                                              "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read() or b"null")
    except urllib.error.HTTPError as error:
        raw = error.read()
        try:
            return error.code, json.loads(raw)
        except ValueError:
            return error.code, raw.decode("utf-8", "replace")


def load_cases(only):
    with open(CASES) as handle:
        cases = [c for c in json.load(handle)["cases"] if c["mode"] == "t2va"]
    if only:
        cases = [c for c in cases if c["id"] in only.split(",")]
    return cases


def prompt_for(case, variant):
    with open(os.path.join(TEXT, case["id"] + "_standard.json")) as handle:
        prompt = json.load(handle)["prompt"]
    if variant == "kana":
        for kanji, kana in KANA.items():
            prompt = prompt.replace(kanji, kana)
    return prompt


def jobs(cases, conditions):
    """Every (case, condition) to make, case by case so each case is complete early.
    The kana condition only where the prompt has Japanese dialogue to change."""
    for case in cases:
        for name, encoder, variant in CONDITIONS:
            if conditions and name not in conditions.split(","):
                continue
            prompt = prompt_for(case, variant)
            if variant == "kana" and prompt == prompt_for(case, "as-written"):
                continue
            yield case, name, encoder, variant, prompt


def request_body(case, encoder, prompt):
    return {"prompt": prompt, "text_encoder": encoder, "size_profile": SIZE, "seconds": case["seconds"],
            "steps": STEPS, "seed": SEED, "speed_mode": "quality", "loras": [], "count": 1}


def swap_used():
    try:
        out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
        return out.split("used = ")[1].split()[0]
    except (IndexError, OSError):
        return None


def open_project(port):
    folder = os.path.join(BASE, "project", "prompt-r2")
    _, project = call(port, "GET", "/api/project")
    if os.path.realpath(project.get("path") or "") == os.path.realpath(folder):
        return folder
    if os.path.isdir(folder):
        status, answer = call(port, "POST", "/api/project/open", {"path": folder})
    else:
        os.makedirs(os.path.dirname(folder), exist_ok=True)
        status, answer = call(port, "POST", "/api/project/new", {"name": "prompt-r2", "directory": os.path.dirname(folder)})
    _, project = call(port, "GET", "/api/project")
    if os.path.realpath(project.get("path") or "") != os.path.realpath(folder):
        sys.exit("could not open the comparison's project: %s %s" % (status, answer))
    return folder


def ready(port):
    status, state = call(port, "GET", "/api/status")
    if status != 200:
        sys.exit("H3cApp's API did not answer: %s %s" % (status, state))
    if not str(state.get("engine_state", "")).startswith("ready"):
        sys.exit("the engine is not ready: %s" % state.get("engine_state"))
    _, caps = call(port, "GET", "/api/capabilities")
    if (caps or {}).get("api_version", 0) < 3:
        sys.exit("H3cApp is older than this script (api_version %s)" % (caps or {}).get("api_version"))
    return state, caps


def command_check(args):
    ready(args.port)
    open_project(args.port)
    _, encoders = call(args.port, "GET", "/api/text-encoders")
    for item in (encoders or {}).get("text_encoders", []):
        print("encoder %-18s ready %s" % (item.get("id"), item.get("ready")))
    refused = 0
    for case, name, encoder, variant, prompt in jobs(load_cases(args.cases), args.conditions):
        status, reply = call(args.port, "POST", "/api/validate", request_body(case, encoder, prompt))
        reply = reply if isinstance(reply, dict) else {"error": reply}
        ok = status == 200 and reply.get("valid") is True
        refused += 0 if ok else 1
        memory = reply.get("memory")
        memory = memory.get("verdict") if isinstance(memory, dict) else memory
        detail = ("memory %s" % memory) if ok else json.dumps(
            {k: reply.get(k) for k in ("problems", "error")}, ensure_ascii=False)[:400]
        print("%-4s %s %-13s %s" % ("ok" if ok else "NO", case["id"], name, detail), flush=True)
    print("%d refused" % refused if refused else "every request validated")
    sys.exit(1 if refused else 0)


def generate_one(args, out_dir, case, name, encoder, variant, prompt):
    stem = "%s_%s" % (case["id"], name)
    video, record = os.path.join(out_dir, stem + ".mp4"), os.path.join(out_dir, stem + ".json")
    if os.path.exists(video) and os.path.exists(record) and not args.redo:
        return "kept"
    body = request_body(case, encoder, prompt)
    body["client_request_id"] = "r2-%s-%s" % (stem, uuid.uuid4().hex[:6])
    swap_before = swap_used()
    started = time.time()
    status, reply = call(args.port, "POST", "/api/generate", body)
    if status != 202:
        return "refused: %s %s" % (status, json.dumps(reply, ensure_ascii=False)[:300])
    job_id = reply["job_id"]
    while True:
        time.sleep(5)
        status, job = call(args.port, "GET", "/api/jobs/" + job_id)
        if status == 200 and job.get("state") in ("completed", "failed", "cancelled", "interrupted"):
            break
    wall = time.time() - started
    if job.get("state") != "completed" or not job.get("result"):
        return "failed: %s %s" % (job.get("state"), job.get("message"))
    _, project = call(args.port, "GET", "/api/project")
    made = next((v for v in project.get("videos", [])
                 if os.path.realpath(v.get("path", "")) == os.path.realpath(job["result"])), {})
    shutil.copyfile(job["result"], video)
    _, caps = call(args.port, "GET", "/api/capabilities")
    with open(record, "w") as handle:
        json.dump({"case": case, "condition": name, "text_encoder": encoder, "prompt_variant": variant,
                   "prompt": prompt, "request": body, "job": job, "project_video": made.get("file"),
                   "seed": made.get("seed"), "generation_seconds": made.get("generation_seconds"),
                   "wall_seconds": round(wall, 1), "swap_used_before": swap_before,
                   "swap_used_after": swap_used(), "build": (caps or {}).get("build"),
                   "app_version": (caps or {}).get("app_version")},
                  handle, ensure_ascii=False, indent=1)
    return "made in %.0f s" % (made.get("generation_seconds") or wall)


def command_run(args):
    ready(args.port)
    open_project(args.port)
    out_dir = os.path.join(BASE, "gen")
    os.makedirs(out_dir, exist_ok=True)
    todo = list(jobs(load_cases(args.cases), args.conditions))
    for number, (case, name, encoder, variant, prompt) in enumerate(todo, 1):
        outcome = generate_one(args, out_dir, case, name, encoder, variant, prompt)
        print("%s %2d/%d %s %-13s %s" % (time.strftime("%H:%M:%S"), number, len(todo), case["id"], name, outcome),
              flush=True)
        write_index(out_dir)
        if outcome.startswith(("failed", "refused")) and not args.keep_going:
            sys.exit(1)


def write_index(out_dir):
    cases = load_cases(None)
    names = [c[0] for c in CONDITIONS]
    rows = []
    for case in cases:
        cells = []
        for name in names:
            stem = "%s_%s" % (case["id"], name)
            path = os.path.join(out_dir, stem + ".json")
            if os.path.exists(path):
                with open(path) as handle:
                    record = json.load(handle)
                cells.append('<td><video src="%s.mp4" controls preload="metadata" width="336"></video>'
                             '<div class="t">%.0f s</div></td>' % (stem, record.get("generation_seconds") or 0))
            else:
                cells.append("<td></td>")
        rows.append("<tr><th>%s<div class=\"p\">%s</div></th>%s</tr>"
                    % (case["id"], html.escape(case["prompt"]), "".join(cells)))
    with open(os.path.join(out_dir, "index.html"), "w") as handle:
        handle.write("<!doctype html><meta charset=utf-8><title>R2 reader comparison</title><style>"
                     "body{font:13px system-ui;margin:16px}td,th{vertical-align:top;padding:4px}"
                     "th{text-align:left;max-width:180px}.p{font-weight:normal;color:#555}.t{color:#777}</style>"
                     "<p>Same prompt (phase 0 Claude standard), seed %s, %s, %d steps; only the text encoder differs.</p>"
                     "<table><tr><th></th>%s</tr>%s</table>"
                     % (SEED, SIZE, STEPS, "".join("<th>%s</th>" % n for n in names), "".join(rows)))


def write_listening(out_dir, seed):
    """listen.html: the cases with dialogue, each condition under a letter in a
    shuffled order, so the lines can be judged by ear without knowing the
    reader; listen-key.json says which letter is which."""
    import random
    shuffle = random.Random(seed)
    key, sections = {}, []
    for case in load_cases(None):
        if not case.get("dialogue"):
            continue
        stems = [n for n, _, _ in CONDITIONS if os.path.exists(os.path.join(out_dir, "%s_%s.mp4" % (case["id"], n)))]
        shuffle.shuffle(stems)
        key[case["id"]] = {chr(65 + i): name for i, name in enumerate(stems)}
        cells = "".join('<td><b>%s</b><br><video src="%s_%s.mp4" controls preload="metadata" width="336"></video></td>'
                        % (chr(65 + i), case["id"], name) for i, name in enumerate(stems))
        sections.append("<h2>%s</h2><p>%s<br>台詞: %s</p><table><tr>%s</tr></table>"
                        % (case["id"], html.escape(case["prompt"]),
                           " / ".join(html.escape(d) for d in case["dialogue"]), cells))
    with open(os.path.join(out_dir, "listen.html"), "w") as handle:
        handle.write("<!doctype html><meta charset=utf-8><title>R2 listening</title><style>"
                     "body{font:14px system-ui;margin:16px}td{vertical-align:top;padding:4px}</style>"
                     "<p>読み手（テキストエンコーダ）の名前を伏せてあります。台詞が聞き取れるか、言い間違い・"
                     "読み間違いがないかを A〜F ごとに書いてください。対応は listen-key.json にあります。</p>%s"
                     % "".join(sections))
    with open(os.path.join(out_dir, "listen-key.json"), "w") as handle:
        json.dump({"seed": seed, "key": key}, handle, ensure_ascii=False, indent=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["check", "run", "index", "listen"])
    parser.add_argument("--port", type=int, default=8420)
    parser.add_argument("--cases", help="comma-separated case ids (default: the ten t2va cases)")
    parser.add_argument("--conditions", help="comma-separated condition names (default: all)")
    parser.add_argument("--redo", action="store_true", help="make again what is already made")
    parser.add_argument("--seed", type=int, default=20261203, help="order of the letters in listen.html")
    parser.add_argument("--keep-going", action="store_true", help="go on after a failure")
    args = parser.parse_args()
    if args.command == "check":
        command_check(args)
    elif args.command == "run":
        command_run(args)
    elif args.command == "listen":
        write_listening(os.path.join(BASE, "gen"), args.seed)
    else:
        write_index(os.path.join(BASE, "gen"))


if __name__ == "__main__":
    main()
