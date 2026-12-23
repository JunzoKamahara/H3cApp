#!/usr/bin/env python3
"""Queue the H3cApp example workflow on a running ComfyUI and wait for it
(Issue #19 integration check, no browser needed).

  comfy_run.py <api workflow.json> [--text TEXT | --text-file F] [--seed N]
               [--seconds N] [--size P] [--steps N] [--clip NAME]
               [--server-url URL] [--copy-video auto|yes|no]
               [--comfy http://127.0.0.1:8188] [--cancel-after S] [--out result.json]

Sets the CLIPTextEncode text, the CLIPLoader file and the H3cApp node's
settings, posts it to /prompt, polls /history/<id>, and prints the H3cApp
node's video_path (or ComfyUI's error). --cancel-after interrupts ComfyUI
after that many seconds (POST /interrupt), to check that the H3cApp job is
cancelled too. When the video_path is a file on this machine (copy_video),
its size and SHA-256 are added to the result. Standard library only.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
import uuid


def call(base, method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=60) as r:
        raw = r.read()
        return json.loads(raw) if raw else {}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("workflow")
    p.add_argument("--text")
    p.add_argument("--text-file")
    p.add_argument("--seed", type=int)
    p.add_argument("--seconds", type=int)
    p.add_argument("--size")
    p.add_argument("--steps", type=int)
    p.add_argument("--clip", help="text encoder file name in models/text_encoders")
    p.add_argument("--server-url", help="the H3cApp node's server_url")
    p.add_argument("--copy-video", choices=["auto", "yes", "no"], help="the H3cApp node's copy_video")
    p.add_argument("--comfy", default="http://127.0.0.1:8188")
    p.add_argument("--cancel-after", type=float)
    p.add_argument("--timeout", type=float, default=7200)
    p.add_argument("--out")
    a = p.parse_args()
    with open(a.workflow, encoding="utf-8") as f:
        graph = json.load(f)
    text = a.text
    if a.text_file:
        with open(a.text_file, encoding="utf-8") as f:
            text = f.read().strip()
    node_id = None
    for key, node in graph.items():
        kind, inputs = node["class_type"], node["inputs"]
        if kind == "CLIPTextEncode" and text is not None:
            inputs["text"] = text
        elif kind == "CLIPLoader" and a.clip:
            inputs["clip_name"] = a.clip
        elif kind == "H3cAppVideoFromConditioning":
            node_id = key
            for name, value in (("seed", a.seed), ("seconds", a.seconds), ("size_profile", a.size),
                                ("steps", a.steps), ("server_url", a.server_url), ("copy_video", a.copy_video)):
                if value is not None:
                    inputs[name] = value
    if node_id is None:
        raise SystemExit("the workflow has no H3cAppVideoFromConditioning node")
    start = time.time()
    queued = call(a.comfy, "POST", "/prompt", {"prompt": graph, "client_id": uuid.uuid4().hex})
    prompt_id = queued["prompt_id"]
    print(f"queued {prompt_id}", flush=True)
    interrupted = False
    result = {"prompt_id": prompt_id}
    while time.time() - start < a.timeout:
        if a.cancel_after is not None and not interrupted and time.time() - start >= a.cancel_after:
            call(a.comfy, "POST", "/interrupt", {})
            interrupted = True
            print(f"interrupted at {time.time() - start:.1f}s", flush=True)
        history = call(a.comfy, "GET", f"/history/{prompt_id}").get(prompt_id)
        if history and history.get("status", {}).get("completed") is not None:
            status = history["status"]
            if status.get("completed") or status.get("status_str") in ("success", "error"):
                result["status"] = status.get("status_str")
                result["seconds"] = round(time.time() - start, 1)
                result["outputs"] = history.get("outputs", {}).get(node_id)
                result["messages"] = [m for m in status.get("messages", []) if m[0] in
                                      ("execution_error", "execution_interrupted", "execution_success")]
                break
        time.sleep(2)
    else:
        result["status"] = "timeout"
    for path in ((result.get("outputs") or {}).get("text") or []):
        if isinstance(path, str) and os.path.isfile(path):
            with open(path, "rb") as f:
                result.setdefault("files", []).append({"path": path, "bytes": os.path.getsize(path),
                                                       "sha256": hashlib.sha256(f.read()).hexdigest()})
    print(json.dumps(result, indent=1, ensure_ascii=False))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1, ensure_ascii=False)
    return 0 if result.get("status") == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
