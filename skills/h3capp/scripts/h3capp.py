#!/usr/bin/env python3
"""Drive H3cApp's local HTTP API (standard library only).

The token is read from the token file the app writes (default
~/Library/Application Support/H3cApp/api-token), from --token-file, or from
standard input with --token-stdin. It is never taken from the command line,
where other accounts on the Mac could read it with `ps`.

Commands (run with -h for the options of each):
  status                    GET /api/status
  capabilities              GET /api/capabilities
  project                   GET /api/project
  jobs [--limit N]          GET /api/jobs
  job ID                    GET /api/jobs/{id}
  generate ...              POST /api/generate (optionally --wait)
  validate ...              POST /api/validate (video bodies only)
  wait ID                   poll a job until it finishes
  cancel [ID]               POST /api/cancel
  fetch-video OUT.mp4       GET /api/result/video into a file
  get PATH / post PATH      any other endpoint

Exit codes: 0 done, 1 the job failed / was cancelled / was interrupted,
2 bad usage or an HTTP error, 3 busy (409), 4 the API is not reachable
(off, or the app is not running), 5 the token was refused (401).
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid

DEFAULT_URL = "http://127.0.0.1:8420"
DEFAULT_TOKEN_FILE = os.path.expanduser("~/Library/Application Support/H3cApp/api-token")
TERMINAL_STATES = {"completed", "failed", "cancelled", "interrupted"}

EXIT_OK, EXIT_JOB_FAILED, EXIT_ERROR, EXIT_BUSY, EXIT_UNREACHABLE, EXIT_UNAUTHORIZED = 0, 1, 2, 3, 4, 5


class APIError(Exception):
    def __init__(self, status, message, body=None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.body = body


def eprint(*args):
    print(*args, file=sys.stderr, flush=True)


def read_token(args):
    if args.token_stdin:
        token = sys.stdin.readline().strip()
        source = "standard input"
    else:
        path = args.token_file or os.environ.get("H3CAPP_TOKEN_FILE") or DEFAULT_TOKEN_FILE
        source = path
        try:
            with open(path, "r", encoding="utf-8") as f:
                token = f.read().strip()
        except FileNotFoundError:
            eprint(f"No token file at {path}. The API is off or H3cApp is not running: "
                   "the user turns it on in H3cApp > General Settings > API (Use the API).")
            sys.exit(EXIT_UNREACHABLE)
    if not token:
        eprint(f"The token from {source} is empty.")
        sys.exit(EXIT_ERROR)
    return token


class Client:
    def __init__(self, base_url, token, timeout=60):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def request(self, method, path, body=None, raw=False):
        if not path.startswith("/"):
            path = "/" + path
        data = None
        headers = {"Authorization": f"Bearer {self.token}"}
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        elif method == "POST":
            data = b"{}"
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base_url + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = resp.read()
                if raw:
                    return resp.status, payload
                return resp.status, json.loads(payload) if payload else None
        except urllib.error.HTTPError as err:
            payload = err.read()
            try:
                parsed = json.loads(payload) if payload else None
            except ValueError:
                parsed = None
            message = (parsed or {}).get("error") if isinstance(parsed, dict) else None
            raise APIError(err.code, message or payload.decode("utf-8", "replace") or err.reason, parsed)
        except urllib.error.URLError as err:
            eprint(f"Cannot reach {self.base_url} ({err.reason}). H3cApp is not running or its API is off: "
                   "the user turns it on in H3cApp > General Settings > API.")
            sys.exit(EXIT_UNREACHABLE)

    def get(self, path):
        return self.request("GET", path)[1]

    def post(self, path, body=None):
        return self.request("POST", path, body)


def fail_on_api_error(err):
    if err.status == 401:
        eprint("401: the token was refused. Read the token file again (the app makes a new one each "
               "launch, and Regenerate… (作り直す…) in General Settings replaces it).")
        sys.exit(EXIT_UNAUTHORIZED)
    if err.status == 409:
        eprint(f"409 (busy or conflict): {err.message}")
        sys.exit(EXIT_BUSY)
    eprint(f"{err.status}: {err.message}")
    sys.exit(EXIT_ERROR)


def print_json(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def app_is_busy(client):
    """True while a generation, an enlargement or a RefMod runs in the app."""
    try:
        st = client.get("/api/status")
    except APIError:
        return False
    return bool(st.get("is_generating") or st.get("upscaling_video") or st.get("refmod_extracting"))


def load_body(args):
    """The request body: --json FILE (or - for stdin), then the flags on top."""
    body = {}
    if args.json:
        if args.json == "-":
            if args.token_stdin:
                eprint("--json - and --token-stdin both need standard input; put the body in a file.")
                sys.exit(EXIT_ERROR)
            body = json.load(sys.stdin)
        else:
            with open(args.json, "r", encoding="utf-8") as f:
                body = json.load(f)
        if not isinstance(body, dict):
            eprint("The JSON body must be an object.")
            sys.exit(EXIT_ERROR)
    if args.prompt_file:
        with open(args.prompt_file, "r", encoding="utf-8") as f:
            body["prompt"] = f.read().strip()
    if args.prompt is not None:
        body["prompt"] = args.prompt
    if args.kind:
        body["kind"] = args.kind
    for flag, key in (("size", "size_profile"), ("image_size", "image_size"), ("seconds", "seconds"),
                      ("steps", "steps"), ("count", "count"), ("text_encoder", "text_encoder"),
                      ("first_frame", "first_frame_path"), ("last_frame", "last_frame_path"),
                      ("continue_from", "continue_from")):
        value = getattr(args, flag, None)
        if value is not None:
            body[key] = value
    if getattr(args, "seed", None) is not None:
        body["seed"] = str(args.seed)
    if getattr(args, "reference", None):
        key = "references" if body.get("kind") == "image" else "reference_paths"
        body[key] = list(body.get(key, [])) + args.reference
    if "prompt" not in body and not body.get("from_form"):
        eprint("A prompt is needed: --prompt, --prompt-file or \"prompt\" in --json.")
        sys.exit(EXIT_ERROR)
    return body


def wait_for_job(client, job_id, interval, timeout, quiet):
    start = time.monotonic()
    last_line = None
    while True:
        try:
            job = client.get(f"/api/jobs/{job_id}")
        except APIError as err:
            fail_on_api_error(err)
        state = job.get("state")
        if state in TERMINAL_STATES:
            return job
        if not quiet:
            try:
                st = client.get("/api/status")
            except APIError:
                st = {}
            if st.get("job_id") == job_id:
                parts = [state]
                if st.get("progress_fraction") is not None:
                    parts.append(f"{st['progress_fraction'] * 100:.0f}%")
                if st.get("stage_title"):
                    parts.append(st["stage_title"])
                if st.get("estimated_remaining_seconds") is not None:
                    parts.append(f"about {st['estimated_remaining_seconds']:.0f} s left")
                batch = st.get("batch")
                if batch:
                    parts.append(f"video {batch.get('index')}/{batch.get('total')}")
                line = " · ".join(str(p) for p in parts)
            else:
                line = str(state)
            if line != last_line:
                eprint(f"[{time.monotonic() - start:6.0f} s] {line}")
                last_line = line
        if timeout and time.monotonic() - start > timeout:
            eprint(f"Still {state} after {timeout} s; the job keeps running in the app. "
                   f"Wait again with: wait {job_id}")
            sys.exit(EXIT_BUSY)
        time.sleep(interval)


def finish(job):
    print_json(job)
    state = job.get("state")
    if state == "completed":
        result = job.get("result")
        if result:
            eprint(f"Done: {result}")
        return EXIT_OK
    eprint(f"The job ended {state}: {job.get('message') or 'no message'}")
    return EXIT_JOB_FAILED


def cmd_generate(client, args):
    body = load_body(args)
    if args.endpoint == "validate":
        try:
            print_json(client.post("/api/validate", body)[1])
        except APIError as err:
            fail_on_api_error(err)
        return EXIT_OK
    body.setdefault("client_request_id", args.client_request_id or f"agent-{uuid.uuid4()}")
    deadline = time.monotonic() + (args.wait_busy or 0)
    announced = False
    while True:
        try:
            status, reply = client.post("/api/generate", body)
            break
        except APIError as err:
            if (args.wait_busy and time.monotonic() < deadline
                    and (err.status == 503 or (err.status == 409 and app_is_busy(client)))):
                if not announced:
                    eprint(f"{err.status}: {err.message} - waiting for the app to be free (up to {args.wait_busy} s)")
                    announced = True
                time.sleep(args.interval)
                continue
            fail_on_api_error(err)
    if not args.wait:
        print_json(reply)
        return EXIT_OK
    job_id = reply.get("job_id")
    eprint(f"Accepted job {job_id} (client_request_id {body['client_request_id']})")
    return finish(wait_for_job(client, job_id, args.interval, args.timeout, args.quiet))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=os.environ.get("H3CAPP_URL", DEFAULT_URL),
                        help=f"API address (default {DEFAULT_URL}, or $H3CAPP_URL)")
    parser.add_argument("--token-file", help="file holding the token (default: the app's own, or $H3CAPP_TOKEN_FILE)")
    parser.add_argument("--token-stdin", action="store_true", help="read the token from the first line of standard input")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status")
    sub.add_parser("capabilities")
    sub.add_parser("project")
    p = sub.add_parser("jobs")
    p.add_argument("--limit", type=int, default=10)
    p = sub.add_parser("job")
    p.add_argument("job_id")
    p = sub.add_parser("wait")
    p.add_argument("job_id")
    p.add_argument("--interval", type=float, default=5)
    p.add_argument("--timeout", type=float, default=0, help="give up waiting after this many seconds (0: never)")
    p.add_argument("--quiet", action="store_true")
    p = sub.add_parser("cancel")
    p.add_argument("job_id", nargs="?")
    p = sub.add_parser("fetch-video")
    p.add_argument("output")
    p = sub.add_parser("get")
    p.add_argument("path")
    p = sub.add_parser("post")
    p.add_argument("path")
    p.add_argument("--json", help="body file (- for standard input)")

    for name in ("generate", "validate"):
        p = sub.add_parser(name)
        p.set_defaults(endpoint=name)
        p.add_argument("--json", help="full request body as a JSON file (- for standard input); flags override it")
        p.add_argument("--prompt")
        p.add_argument("--prompt-file", help="read the prompt from a file (keeps long prompts out of the shell)")
        p.add_argument("--kind", choices=["video", "image"])
        p.add_argument("--size", help="video size_profile, e.g. custom-256x256, square-small, landscape-medium")
        p.add_argument("--image-size", help="image size for --kind image, e.g. 1024x1024")
        p.add_argument("--seconds", type=int)
        p.add_argument("--steps", type=int)
        p.add_argument("--seed", type=int)
        p.add_argument("--count", type=int)
        p.add_argument("--text-encoder")
        p.add_argument("--first-frame", help="first frame image path")
        p.add_argument("--last-frame", help="last frame image path")
        p.add_argument("--reference", action="append", help="reference path (repeat for several)")
        p.add_argument("--continue-from", help="file name of a project video to continue")
        if name == "generate":
            p.add_argument("--client-request-id", help="your own ID, so a resend starts nothing new (default: a new UUID)")
            p.add_argument("--wait", action="store_true", help="poll the job until it finishes and print it")
            p.add_argument("--wait-busy", type=float, default=0,
                           help="on 409 while the app is busy, or 503 while it gets ready to update, keep trying for this many seconds")
            p.add_argument("--interval", type=float, default=5)
            p.add_argument("--timeout", type=float, default=0)
            p.add_argument("--quiet", action="store_true")

    args = parser.parse_args()
    client = Client(args.url, read_token(args))

    try:
        if args.command == "status":
            print_json(client.get("/api/status"))
        elif args.command == "capabilities":
            print_json(client.get("/api/capabilities"))
        elif args.command == "project":
            print_json(client.get("/api/project"))
        elif args.command == "jobs":
            print_json(client.get(f"/api/jobs?limit={args.limit}"))
        elif args.command == "job":
            print_json(client.get(f"/api/jobs/{args.job_id}"))
        elif args.command == "wait":
            return finish(wait_for_job(client, args.job_id, args.interval, args.timeout, args.quiet))
        elif args.command == "cancel":
            print_json(client.post("/api/cancel", {"job_id": args.job_id} if args.job_id else {})[1])
        elif args.command == "fetch-video":
            _, data = client.request("GET", "/api/result/video", raw=True)
            with open(args.output, "wb") as f:
                f.write(data)
            eprint(f"Wrote {len(data)} bytes to {args.output}")
        elif args.command == "get":
            print_json(client.get(args.path))
        elif args.command == "post":
            body = None
            if args.json:
                if args.json == "-":
                    if args.token_stdin:
                        eprint("--json - and --token-stdin both need standard input; put the body in a file.")
                        return EXIT_ERROR
                    body = json.load(sys.stdin)
                else:
                    with open(args.json, encoding="utf-8") as f:
                        body = json.load(f)
            if isinstance(body, dict) and body.get("confirm_license") is True:
                eprint("Refused: confirm_license accepts a model license on the user's behalf. "
                       "The user accepts licenses themselves, in the app.")
                return EXIT_ERROR
            print_json(client.post(args.path, body)[1])
        else:
            return cmd_generate(client, args)
    except APIError as err:
        fail_on_api_error(err)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
