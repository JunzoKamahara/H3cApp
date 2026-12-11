#!/usr/bin/env python3
"""H4 of docs/plans/PROMPT_PLAN.ja.md: GET /api/capabilities, POST /api/validate
and POST /api/draft against a running H3cApp built from this branch.

    python3 tools/prompt_h4/api_check.py [--port 8420] [--project-dir DIR]

Opens the test project first (so a draft lands there, not in the user's
own), then checks: validate changes nothing (form revision, prompt, LoRA
list) whether the body is good, malformed or refused by the form's own
checks; draft changes nothing when refused or when the revision does not
match, and changes the form without starting a generation when it
succeeds. Prints one line per check and exits non-zero if any fails.
Standard library only; the token is read from H3cApp's file per request.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request

TOKEN = os.path.expanduser("~/Library/Application Support/H3cApp/api-token")


def call(port, method, path, body=None):
    with open(TOKEN) as handle:
        token = handle.read().strip()
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=data, method=method,
                                     headers={"Authorization": "Bearer " + token,
                                              "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, json.loads(response.read() or b"null")
    except urllib.error.HTTPError as error:
        raw = error.read()
        try:
            return error.code, json.loads(raw)
        except ValueError:
            return error.code, raw.decode("utf-8", "replace")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=8420)
    parser.add_argument("--project-dir", default=os.path.expanduser("~/H3cApp-models/prompt-h2/project"))
    parser.add_argument("--project-name", default="H3 Prompt Studio test")
    arguments = parser.parse_args()
    port = arguments.port
    failures = []

    def check(name, ok, detail=""):
        print("%-4s %s %s" % ("ok" if ok else "FAIL", name, detail))
        if not ok:
            failures.append(name)

    folder = os.path.join(arguments.project_dir, arguments.project_name)
    status, project = call(port, "GET", "/api/project")
    if project.get("path") != folder:
        call(port, "POST", "/api/project/open", {"path": folder})
    status, project = call(port, "GET", "/api/project")
    check("test project open", project.get("path") == folder, project.get("path", ""))

    status, caps = call(port, "GET", "/api/capabilities")
    check("capabilities 200", status == 200)
    encoders = {e["id"]: e for e in caps.get("text_encoders", [])}
    check("capabilities: api_version 2 or later", (caps.get("api_version") or 0) >= 2)
    check("capabilities: light encoders cannot chain",
          all(not e["can"]["chained"] for i, e in encoders.items() if i != "standard"))
    check("capabilities: standard availability is the model's", "available" in encoders.get("standard", {}),
          str(caps.get("video_model")))

    def state():
        _, status_body = call(port, "GET", "/api/status")
        _, loras = call(port, "GET", "/api/loras")
        return status_body.get("form_revision"), status_body.get("form", {}).get("prompt"), json.dumps(loras, sort_keys=True), status_body

    revision, prompt, loras, _ = state()
    check("status has form_revision", bool(revision), revision or "")

    good = {"prompt": "integrated_multimodal_description: [Shot 1] A cat sleeps on a windowsill.",
            "text_encoder": "standard", "size_profile": "custom-672x384", "seconds": 3, "steps": 8,
            "seed": "1", "speed_mode": "quality", "reuse": 2, "loras": [], "count": 1}

    status, body = call(port, "POST", "/api/validate", good)
    after = state()
    check("validate good: 200 and valid", status == 200 and body.get("valid") is True, str(body.get("problems")))
    check("validate good: normalized prompt", (body.get("normalized") or {}).get("prompt") == good["prompt"])
    check("validate good: form unchanged", after[:3] == (revision, prompt, loras))

    status, body = call(port, "POST", "/api/validate", dict(good, steps=99))
    after = state()
    check("validate malformed: 200, not valid, 400 inside", status == 200 and body.get("valid") is False
          and body.get("status") == 400, body.get("error", ""))
    check("validate malformed: form unchanged", after[:3] == (revision, prompt, loras))

    light = dict(good, text_encoder="qwen3vl-4b",
                 clips=[{"seconds": 3, "prompt": "a"}, {"seconds": 3, "prompt": "b", "images": "same", "audio": "none"}])
    light.pop("seconds")
    status, body = call(port, "POST", "/api/validate", light)
    after = state()
    check("validate light + clips: refused by the form's checks", status == 200 and body.get("valid") is False
          and bool(body.get("problems")), (body.get("problems") or [""])[0][:90])
    check("validate light + clips: form unchanged", after[:3] == (revision, prompt, loras))

    _, lora_list = call(port, "GET", "/api/loras")
    names = [entry["name"] for entry in (lora_list if isinstance(lora_list, list) else lora_list.get("loras", []))]
    if names:
        status, body = call(port, "POST", "/api/validate", dict(good, loras=[{"name": names[0], "strength": 0.37}]))
        after = state()
        check("validate with a LoRA strength: LoRA list unchanged", after[2] == loras and after[0] == revision,
              names[0])

    status, body = call(port, "POST", "/api/draft", dict(good, expected_form_revision="0000000000000000"))
    after = state()
    check("draft stale revision: 409", status == 409, str(body)[:100])
    check("draft stale revision: form unchanged", after[:3] == (revision, prompt, loras))

    status, body = call(port, "POST", "/api/draft", dict(good, steps=99, expected_form_revision=revision))
    after = state()
    check("draft malformed: 400", status == 400, str(body)[:100])
    check("draft malformed: form unchanged", after[:3] == (revision, prompt, loras))

    status, body = call(port, "POST", "/api/draft", dict(good, expected_form_revision=revision))
    after = state()
    check("draft good: 200 ok", status == 200 and body.get("ok") is True, str(body.get("problems")))
    check("draft good: form now holds the request", after[1] == good["prompt"])
    check("draft good: revision moved and reported", after[0] != revision and after[0] == body.get("form_revision"))
    check("draft good: nothing generating", after[3].get("is_generating") is False)

    print("%d checks failed" % len(failures) if failures else "all checks passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
