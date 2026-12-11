#!/usr/bin/env python3
"""H5 of docs/plans/PROMPT_PLAN.ja.md: API jobs against a running H3cApp built
from this branch (it generates short videos in the test project).

    python3 tools/prompt_h5/job_check.py run [--port 8420]
    python3 tools/prompt_h5/job_check.py start-for-restart     # prints a job id
    python3 tools/prompt_h5/job_check.py after-restart JOB_ID

"run" checks: capabilities api_version 3; a generation with a
client_request_id gets a job; the same id and body again returns the same
job and starts nothing; the same id with another body is refused; the job
is found by its id and by the client id; cancelling an unknown job or a job
that is not running cancels nothing; the job completes with its video; a
second job is cancelled by its own id and ends "cancelled".
"start-for-restart" starts a job and prints its id once it runs; quit the
app (kill -TERM), start it again, then "after-restart" checks that the job
is "interrupted" and its client id still refuses a different body.
Standard library only; the token is read from H3cApp's file per request.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid

TOKEN = os.path.expanduser("~/Library/Application Support/H3cApp/api-token")
PROJECT = os.path.expanduser("~/H3cApp-models/prompt-h2/project/H3 Prompt Studio test")
failures = []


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


def check(name, ok, detail=""):
    print("%-4s %s %s" % ("ok" if ok else "FAIL", name, detail), flush=True)
    if not ok:
        failures.append(name)


def body(prompt, client_id=None):
    request = {"prompt": "integrated_multimodal_description: [Shot 1] " + prompt,
               "text_encoder": "qwen3vl-4b", "size_profile": "custom-672x384", "seconds": 1, "steps": 8,
               "seed": "7", "speed_mode": "quality", "reuse": 2, "loras": [], "count": 1}
    if client_id:
        request["client_request_id"] = client_id
    return request


def open_project(port):
    _, project = call(port, "GET", "/api/project")
    if project.get("path") != PROJECT:
        call(port, "POST", "/api/project/open", {"path": PROJECT})
    _, project = call(port, "GET", "/api/project")
    check("test project open", project.get("path") == PROJECT, project.get("path", ""))


def wait_job(port, job_id, states, timeout=900):
    start = time.time()
    while time.time() - start < timeout:
        _, job = call(port, "GET", "/api/jobs/" + job_id)
        if job.get("state") in states:
            return job
        time.sleep(1)
    return job


def run(port):
    open_project(port)
    _, caps = call(port, "GET", "/api/capabilities")
    check("capabilities: api_version 3", caps.get("api_version") == 3)
    check("capabilities: jobs listed", "GET /api/jobs/{id}" in caps.get("endpoints", [])
          and (caps.get("jobs") or {}).get("cancel_by_job_id") is True)

    client = "h5-check-" + uuid.uuid4().hex[:8]
    first = body("A red paper boat drifts on a calm pond.", client)
    status, reply = call(port, "POST", "/api/generate", first)
    job_id = (reply or {}).get("job_id") if isinstance(reply, dict) else None
    check("generate with client_request_id: 202 and a job", status == 202 and bool(job_id), str(reply)[:120])
    if not job_id:
        return

    status, again = call(port, "POST", "/api/generate", dict(reversed(list(first.items()))))
    check("same id, same body (keys reordered): the same job, duplicate", status == 200
          and again.get("job_id") == job_id and again.get("duplicate") is True, str(again)[:120])
    status, other = call(port, "POST", "/api/generate", body("A blue paper boat.", client))
    check("same id, different body: 409", status == 409, str(other)[:120])

    _, by_client = call(port, "GET", "/api/jobs?client_request_id=" + client)
    check("found by client_request_id", by_client.get("job_id") == job_id)
    _, listing = call(port, "GET", "/api/jobs?limit=5")
    check("listed newest first", (listing.get("jobs") or [{}])[0].get("job_id") == job_id
          and listing.get("active_job") == job_id)
    running = wait_job(port, job_id, ["running", "completed", "failed", "cancelled"], timeout=120)
    check("job runs", running.get("state") in ("running", "completed"), running.get("state"))
    _, status_body = call(port, "GET", "/api/status")
    check("status names the job", status_body.get("job_id") in (job_id, None))

    status, reply = call(port, "POST", "/api/cancel", {"job_id": "no-such-job"})
    check("cancel an unknown job: 404", status == 404)
    _, still = call(port, "GET", "/api/jobs/" + job_id)
    check("... and the running job goes on", still.get("state") in ("running", "completed")
          and not still.get("cancel_requested"))

    done = wait_job(port, job_id, ["completed", "failed", "cancelled"])
    check("job completes with its video", done.get("state") == "completed" and bool(done.get("result"))
          and os.path.exists(done.get("result") or ""), "%s %s" % (done.get("state"), done.get("message")))
    status, reply = call(port, "POST", "/api/cancel", {"job_id": job_id})
    check("cancel a finished job: 409", status == 409, str(reply)[:100])

    second = body("A green paper boat drifts on a calm pond.", "h5-check-" + uuid.uuid4().hex[:8])
    second["seconds"] = 3
    status, reply = call(port, "POST", "/api/generate", second)
    second_id = reply.get("job_id") if isinstance(reply, dict) else None
    check("second job accepted", status == 202 and bool(second_id), str(reply)[:100])
    if not second_id:
        return
    wait_job(port, second_id, ["running"], timeout=120)
    time.sleep(3)
    status, reply = call(port, "POST", "/api/cancel", {"job_id": job_id})
    check("cancel the first (finished) job while the second runs: 409", status == 409)
    status, reply = call(port, "POST", "/api/cancel", {"job_id": second_id})
    check("cancel the second by its id: 200", status == 200 and reply.get("job_id") == second_id, str(reply)[:100])
    ended = wait_job(port, second_id, ["completed", "failed", "cancelled"], timeout=300)
    check("second job ends cancelled", ended.get("state") == "cancelled", ended.get("state"))
    _, first_again = call(port, "GET", "/api/jobs/" + job_id)
    check("first job still completed", first_again.get("state") == "completed")


def start_for_restart(port):
    open_project(port)
    client = "h5-restart-" + uuid.uuid4().hex[:8]
    request = body("A yellow paper boat drifts on a calm pond.", client)
    request["seconds"] = 5
    status, reply = call(port, "POST", "/api/generate", request)
    job_id = reply.get("job_id") if isinstance(reply, dict) else None
    check("restart job accepted", status == 202 and bool(job_id), str(reply)[:100])
    if job_id:
        job = wait_job(port, job_id, ["running"], timeout=120)
        check("restart job runs", job.get("state") == "running", job.get("state"))
        print("JOB", job_id, client)


def after_restart(port, job_id):
    _, job = call(port, "GET", "/api/jobs/" + job_id)
    check("after a restart the job is interrupted", job.get("state") == "interrupted",
          "%s %s" % (job.get("state"), job.get("message")))
    client = job.get("client_request_id")
    if client:
        status, _ = call(port, "POST", "/api/generate", body("Something else.", client))
        check("its client id still refuses a different body", status == 409)
        status, same = call(port, "POST", "/api/generate", dict(body("A yellow paper boat drifts on a calm pond.",
                                                                     client), seconds=5))
        check("and the same body returns the interrupted job, not a new one",
              status == 200 and same.get("job_id") == job_id and same.get("state") == "interrupted")
    _, status_body = call(port, "GET", "/api/status")
    check("nothing generating after the restart", status_body.get("is_generating") is False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("phase", choices=["run", "start-for-restart", "after-restart"])
    parser.add_argument("job", nargs="?")
    parser.add_argument("--port", type=int, default=8420)
    arguments = parser.parse_args()
    if arguments.phase == "run":
        run(arguments.port)
    elif arguments.phase == "start-for-restart":
        start_for_restart(arguments.port)
    else:
        after_restart(arguments.port, arguments.job)
    print("%d checks failed" % len(failures) if failures else "all checks passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
