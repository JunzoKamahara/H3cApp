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
  cancel ID                 POST /api/cancel (only a job you started)
  fetch-video OUT.mp4       GET /api/result/video into a file
  fetch-result ID OUT       GET /api/jobs/{id}/result into a file (an MP4, rows or latents)
  generate-conditioning F   POST /api/generate with text conditioning (--latent-out: the latents only;
                            --latent F --denoise X: start from latents)
  encode-text --prompt ...  POST /api/encode/text (a prompt to rows; --out writes them)
  decode-latents FILE       POST /api/decode (latents to an MP4 in the project)
  encode-media FILE         POST /api/encode/video (a video or image to latents; --out writes them)
  upload FILE               POST /api/uploads (a PNG, JPEG or WebP; prints its "ref")
  delete-upload ID          DELETE /api/uploads/{id}
  get PATH / post PATH      any other endpoint

Exit codes: 0 done, 1 the job failed / was cancelled / was interrupted,
2 invalid input (including a failed validation) or an HTTP error,
3 conflict (409) or wait limit reached, 4 API unreachable or transport
timeout, 5 the token was refused (401).
"""

import argparse
import http.client
import json
import math
import os
import socket
import sys
import time
import urllib.error
import urllib.parse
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


def seconds(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a finite, nonnegative number of seconds")
    return number


def positive_seconds(value):
    number = seconds(value)
    if number == 0:
        raise argparse.ArgumentTypeError("expected a positive number of seconds")
    return number


def interval_seconds(value):
    number = seconds(value)
    if number == 0:
        raise argparse.ArgumentTypeError("the polling interval must be positive")
    return number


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
        except (OSError, UnicodeDecodeError) as err:
            # The message names the path, never the file's contents.
            eprint(f"Cannot read the token file {path}: {getattr(err, 'strerror', None) or type(err).__name__}.")
            sys.exit(EXIT_ERROR)
    if not token:
        eprint(f"The token from {source} is empty.")
        sys.exit(EXIT_ERROR)
    # One line of visible ASCII, as the app writes it. Anything else (a second
    # line, spaces, control characters) would make the HTTP library reject the
    # header with an error that quotes it, token included.
    if any(not ("!" <= ch <= "~") for ch in token):
        eprint(f"The token from {source} is not a single line of visible characters; "
               "read it again from H3cApp's token file.")
        sys.exit(EXIT_ERROR)
    return token


def checked_post_body(url, body):
    # Apply the same rules to the shortcuts and to generic POSTs. The app
    # splits off the query before percent-decoding the path.
    if isinstance(body, dict) and "confirm_license" in body:
        eprint("Refused: only the user may accept licenses in the app. Omit confirm_license.")
        sys.exit(EXIT_ERROR)
    if urllib.parse.unquote(urllib.parse.urlsplit(url).path) == "/api/cancel":
        job_id = body.get("job_id") if isinstance(body, dict) else None
        if not isinstance(job_id, str) or not job_id.strip():
            eprint("Refused: cancellation requires the job_id of a job you started.")
            sys.exit(EXIT_ERROR)
        return {"job_id": job_id}
    return {} if body is None else body


class WaitLimit(Exception):
    """The wait's own deadline passed while a request was in flight."""


# How long an upload may go without the app's answer once its picture is
# sent: the app waits up to 30 s for its converter, converts for up to 60 s
# and then writes the PNG (docs/API.md), so the ordinary 60 s is not enough.
UPLOAD_TIMEOUT = 180


class Client:
    def __init__(self, base_url, token, timeout=60):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def request(self, method, path, body=None, raw=False, deadline=None, data=None, content_type=None,
                timeout=None):
        """deadline (a time.monotonic() value) caps this request's timeout; a
        transport error once it has passed raises WaitLimit instead of exiting.
        data and content_type send bytes as they are instead of a JSON body.
        timeout replaces the client's for this request."""
        if not path.startswith("/"):
            path = "/" + path
        url = self.base_url + path
        headers = {"Authorization": f"Bearer {self.token}"}
        if data is not None:
            headers["Content-Type"] = content_type
        else:
            if method == "POST":
                body = checked_post_body(url, body)
            if body is not None:
                data = json.dumps(body).encode("utf-8")
                headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        timeout = timeout or self.timeout
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise WaitLimit()
            timeout = min(timeout, remaining)
        try:
            return self._send(req, raw, timeout)
        except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError, http.client.IncompleteRead) as err:
            if deadline is not None and time.monotonic() >= deadline:
                raise WaitLimit() from None
            eprint(f"API connection failed ({err}). Check H3cApp and its API settings.")
            if path == "/api/uploads":
                eprint("The app may still keep the picture (it expires in 24 hours); "
                       "a longer --timeout waits for its answer.")
            if isinstance(body, dict) and body.get("client_request_id"):
                eprint(f"Check jobs before retrying. Reuse client_request_id {body['client_request_id']} "
                       "with the same request if the reply was lost.")
            sys.exit(EXIT_UNREACHABLE)

    def _send(self, req, raw, timeout):
        # Reading either a successful response or an HTTP error can time out.
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = resp.read()
                if raw:
                    return resp.status, payload
                return resp.status, json.loads(payload) if payload else None
        except urllib.error.HTTPError as err:
            with err:
                payload = err.read()
            try:
                parsed = json.loads(payload) if payload else None
            except ValueError:
                parsed = None
            message = parsed.get("error") if isinstance(parsed, dict) else None
            raise APIError(err.code, message or payload.decode("utf-8", "replace") or err.reason, parsed)

    def get(self, path, deadline=None):
        return self.request("GET", path, deadline=deadline)[1]

    def post(self, path, body=None, deadline=None):
        return self.request("POST", path, body, deadline=deadline)

    def upload(self, file_path, timeout=UPLOAD_TIMEOUT):
        """POST /api/uploads: one picture as multipart/form-data (the part
        "file"), with Content-Length, as the app requires; waiting `timeout`
        seconds for the app's answer."""
        with open(file_path, "rb") as f:
            content = f.read()
        boundary = "h3capp-" + uuid.uuid4().hex
        while boundary.encode() in content:
            boundary = "h3capp-" + uuid.uuid4().hex
        name = "".join(c for c in os.path.basename(file_path) if c >= " " and c != "\x7f")
        name = name.replace("\\", "\\\\").replace('"', '\\"') or "image"
        ext = os.path.splitext(file_path)[1].lower()
        part_type = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                     ".webp": "image/webp"}.get(ext, "application/octet-stream")
        head = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
                f"Content-Type: {part_type}\r\n\r\n").encode("utf-8")
        data = head + content + f"\r\n--{boundary}--\r\n".encode()
        return self.request("POST", "/api/uploads", data=data,
                            content_type=f"multipart/form-data; boundary={boundary}", timeout=timeout)[1]


    def generate_conditioning(self, file_path, params, latent_path=None):
        """POST /api/generate with text conditioning made elsewhere (issue
        #19): the parts "params" (JSON) and "positive_conditioning" (the
        safetensors in GET /api/capabilities, "external_conditioning"), and
        "latent" (latents to start from, with params' "denoise") if given."""
        files = [("positive_conditioning", file_path)]
        if latent_path:
            files.append(("latent", latent_path))
        return self._json_and_files("/api/generate", params, files)

    def decode_latents(self, file_path, params):
        """POST /api/decode (issue #19 Phase 2): the parts "params" (JSON)
        and "latent" (the safetensors in GET /api/capabilities, "decode")."""
        return self._json_and_files("/api/decode", params, [("latent", file_path)])

    def encode_media(self, file_path, params):
        """POST /api/encode/video (issue #19 P2-5): the parts "params" (JSON)
        and "media" (an MP4, QuickTime, PNG or JPEG file, recognized by the
        app from its first bytes)."""
        return self._json_and_files("/api/encode/video", params, [("media", file_path)])

    def _json_and_files(self, path, params, files):
        """multipart/form-data: the part "params" (JSON), then each
        (part name, file path) of `files` as application/octet-stream."""
        contents = []
        for part, file_path in files:
            with open(file_path, "rb") as f:
                contents.append((part, f.read()))
        text = json.dumps(params).encode("utf-8")
        boundary = "h3capp-" + uuid.uuid4().hex
        while boundary.encode() in text or any(boundary.encode() in content for _, content in contents):
            boundary = "h3capp-" + uuid.uuid4().hex
        data = (f'--{boundary}\r\nContent-Disposition: form-data; name="params"\r\n'
                "Content-Type: application/json\r\n\r\n").encode() + text
        for part, content in contents:
            data += (f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="{part}"\r\n'
                     "Content-Type: application/octet-stream\r\n\r\n").encode() + content
        data += f"\r\n--{boundary}--\r\n".encode()
        return self.request("POST", path, data=data,
                            content_type=f"multipart/form-data; boundary={boundary}", timeout=UPLOAD_TIMEOUT)[1]


def cmd_generate_conditioning(client, args):
    caps = client.get("/api/capabilities").get("external_conditioning")
    if not isinstance(caps, dict):
        eprint("This H3cApp does not take external conditioning; update it.")
        return EXIT_ERROR
    if args.denoise is not None and not args.latent:
        eprint("--denoise needs --latent: the latents to start from.")
        return EXIT_ERROR
    if args.latent and (args.size or args.seconds is not None or args.pi_h3):
        eprint("With --latent, the size and length are the latents' own, and a pi-H3 adapter cannot be used: "
               "leave out --size, --seconds and --pi-h3.")
        return EXIT_ERROR
    params = {"kind": "video"}
    for key, value in (("seconds", args.seconds), ("size_profile", args.size), ("steps", args.steps),
                       ("seed", args.seed), ("denoise", args.denoise)):
        if value is not None:
            params[key] = value
    if args.seed is not None and args.seed > 2 ** 53:
        # A JSON number is read as a double: exact only up to 2^53, so a
        # larger seed goes as a decimal string (as the ComfyUI node sends it).
        params["seed"] = str(args.seed)
    if args.pi_h3:
        params["loras"] = [args.pi_h3]
    if args.latent_out:
        params["output"] = "latent"
    if args.gguf_int8_stream:
        params["gguf_int8_stream"] = args.gguf_int8_stream == "on"
    params["client_request_id"] = args.client_request_id or f"agent-{uuid.uuid4()}"
    reply = client.generate_conditioning(args.file, params, latent_path=args.latent)
    if not args.wait and not args.latent_out:
        print_json(reply)
        return EXIT_OK
    job_id = reply.get("job_id")
    eprint(f"Accepted job {job_id} (client_request_id {params['client_request_id']})")
    job = wait_for_job(client, job_id, args.interval, args.timeout, args.quiet)
    if args.latent_out and job.get("state") == "completed":
        fetch_result(client, job_id, args.latent_out)
    return finish(job)


def cmd_encode_text(client, args):
    if not isinstance(client.get("/api/capabilities").get("text_encode"), dict):
        eprint("This H3cApp does not encode a prompt alone; update it.")
        return EXIT_ERROR
    if (args.prompt is None) == (args.prompt_file is None):
        eprint("Give the prompt with --prompt or --prompt-file (one of them).")
        return EXIT_ERROR
    if args.prompt_file:
        with open(args.prompt_file, encoding="utf-8") as f:
            prompt = f.read()
    else:
        prompt = args.prompt
    body = {"prompt": prompt, "client_request_id": args.client_request_id or f"agent-{uuid.uuid4()}"}
    _, reply = client.post("/api/encode/text", body)
    if not args.wait and not args.out:
        print_json(reply)
        return EXIT_OK
    job_id = reply.get("job_id")
    eprint(f"Accepted job {job_id} (client_request_id {body['client_request_id']})")
    job = wait_for_job(client, job_id, args.interval, args.timeout, args.quiet)
    if args.out and job.get("state") == "completed":
        fetch_result(client, job_id, args.out)
    return finish(job)


def cmd_decode_latents(client, args):
    if not isinstance(client.get("/api/capabilities").get("decode"), dict):
        eprint("This H3cApp does not decode latents; update it.")
        return EXIT_ERROR
    params = {"client_request_id": args.client_request_id or f"agent-{uuid.uuid4()}"}
    reply = client.decode_latents(args.file, params)
    if not args.wait:
        print_json(reply)
        return EXIT_OK
    job_id = reply.get("job_id")
    eprint(f"Accepted job {job_id} (client_request_id {params['client_request_id']})")
    return finish(wait_for_job(client, job_id, args.interval, args.timeout, args.quiet))


def cmd_encode_media(client, args):
    if not isinstance(client.get("/api/capabilities").get("encode_video"), dict):
        eprint("This H3cApp does not encode videos or images into latents; update it.")
        return EXIT_ERROR
    params = {"client_request_id": args.client_request_id or f"agent-{uuid.uuid4()}"}
    for key, value in (("size_profile", args.size), ("seconds", args.seconds), ("start", args.start)):
        if value is not None:
            params[key] = value
    reply = client.encode_media(args.file, params)
    if not args.wait and not args.out:
        print_json(reply)
        return EXIT_OK
    job_id = reply.get("job_id")
    eprint(f"Accepted job {job_id}: {reply.get('frames')} frames at {reply.get('width')}x{reply.get('height')} "
           f"(client_request_id {params['client_request_id']})")
    job = wait_for_job(client, job_id, args.interval, args.timeout, args.quiet)
    if args.out and job.get("state") == "completed":
        fetch_result(client, job_id, args.out)
    return finish(job)


def fetch_result(client, job_id, output):
    """GET /api/jobs/{id}/result into `output`."""
    _, data = client.request("GET", f"/api/jobs/{urllib.parse.quote(job_id, safe='')}/result", raw=True)
    with open(output, "wb") as f:
        f.write(data)
    eprint(f"Wrote {len(data)} bytes to {output}")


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


# The 409 texts (the app speaks English and Japanese) that only say the slot
# is taken for now: another generation (also a cache build or files being
# moved), a video or images being brought in, an enlargement, the app getting
# ready to update, or H3cApp Prompt Helper's local LLM holding the GPU, which
# /api/status does not show. Only these are retried. Any other 409 is a
# conflict in the request itself (a client_request_id reused with another
# body, a text encoder not set up, ...) and is never retried, even while
# something else happens to be running.
TRANSIENT_409 = (
    "a generation is already running",
    "Bringing in the video", "動画を取り込んでいます",
    "Importing images", "画像を取り込んでいます",
    "is being enlarged", "を拡大しています",
    "getting ready to update", "更新して再起動する準備",
    "Checking what the add-on model", "の種類を確認しています",
)


# From v0.15.2 a 409 that is not about the request carries a "code": these
# clear by themselves (the video model finishes loading on its own). With no
# video model selected, or one that failed to load, the user has to act: never
# retried - older apps answered those "a generation is already running".
TRANSIENT_409_CODES = ("generation_running", "busy", "model_loading")
USER_409_CODES = ("model_not_selected", "model_load_failed")


def is_transient_busy(err):
    """True for an answer that waiting can clear: 503 while the app gets ready
    to update, or a 409 whose code or text says the app (or the GPU) is busy."""
    if err.status == 503:
        return True
    if err.status != 409:
        return False
    code = err.body.get("code") if isinstance(err.body, dict) else None
    if code in USER_409_CODES:
        return False
    if code in TRANSIENT_409_CODES:
        return True
    message = err.message or ""
    if any(text in message for text in TRANSIENT_409):
        return True
    return "Prompt Helper" in message and "GPU" in message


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
    if getattr(args, "gguf_int8_stream", None):
        body["gguf_int8_stream"] = args.gguf_int8_stream == "on"
    if getattr(args, "reference", None):
        # Like every other flag, --reference replaces what the JSON had, so
        # the pictures and their <Picture N> order are exactly the flags'.
        key = "references" if body.get("kind") == "image" else "reference_paths"
        body[key] = list(args.reference)
    if "prompt" not in body and not body.get("from_form"):
        eprint("A prompt is needed: --prompt, --prompt-file or \"prompt\" in --json.")
        sys.exit(EXIT_ERROR)
    return body


def wait_for_job(client, job_id, interval, timeout, quiet):
    start = time.monotonic()
    deadline = start + timeout if timeout else math.inf
    last_line = None
    state = "waiting"
    limit = None if math.isinf(deadline) else deadline

    def stop():
        eprint(f"Last state: {state}. Stopped waiting after {timeout} s without cancelling. "
               f"Wait again with: wait {job_id}")
        sys.exit(EXIT_BUSY)

    def token_changed():
        # The job was accepted and goes on; only the token changed.
        # Generating again would start a second one.
        eprint(f"401: the token changed while waiting. Job {job_id} was accepted and goes on in the "
               f"app; follow it with: wait {job_id} (do not generate again).")
        sys.exit(EXIT_UNAUTHORIZED)

    while True:
        if time.monotonic() >= deadline:
            stop()
        try:
            job = client.get(f"/api/jobs/{job_id}", deadline=limit)
        except WaitLimit:
            stop()
        except APIError as err:
            if err.status == 401:
                token_changed()
            fail_on_api_error(err)
        state = job.get("state")
        if state in TERMINAL_STATES:
            return job
        if not quiet:
            try:
                st = client.get("/api/status", deadline=limit)
            except WaitLimit:
                stop()
            except APIError as err:
                # Progress is optional, but a refused token is not: say so
                # now, with exit 5, rather than at the next poll or not at all.
                if err.status == 401:
                    token_changed()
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
        time.sleep(min(interval, max(0, deadline - time.monotonic())))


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
        report = client.post("/api/validate", body)[1]
        print_json(report)
        return EXIT_OK if isinstance(report, dict) and report.get("valid") is True else EXIT_ERROR
    if args.client_request_id is not None:
        body["client_request_id"] = args.client_request_id
    elif "client_request_id" not in body:
        body["client_request_id"] = f"agent-{uuid.uuid4()}"
    deadline = time.monotonic() + args.wait_busy
    announced = False
    # The first request runs with the usual timeout; retries are bounded by
    # the --wait-busy deadline, even while one is in flight.
    attempt_deadline = None
    while True:
        try:
            _, reply = client.post("/api/generate", body, deadline=attempt_deadline)
            break
        except WaitLimit:
            eprint(f"Stopped at the --wait-busy limit ({args.wait_busy:g} s) while a retry was in flight. "
                   f"It may have reached the app: check jobs, and resend with client_request_id "
                   f"{body['client_request_id']} to get that job without starting another.")
            return EXIT_BUSY
        except APIError as err:
            if err.status == 401:
                eprint(f"401: the token was refused, so nothing was started. Resend with --client-request-id "
                       f"{body['client_request_id']} and the same request: if an earlier try did start a job, "
                       "the app returns it instead of starting another.")
                return EXIT_UNAUTHORIZED
            # Without --wait-busy, or for a real conflict, report it as is.
            if not args.wait_busy or not is_transient_busy(err):
                raise
            attempt_deadline = deadline
            remaining = deadline - time.monotonic()
            if remaining > 0:
                if not announced:
                    eprint(f"{err.status}: {err.message} - waiting for the app to be free (up to {args.wait_busy:g} s)")
                    announced = True
                time.sleep(min(args.interval, remaining))
            if time.monotonic() >= deadline:
                eprint(f"{err.status}: {err.message} - still not free after {args.wait_busy:g} s; "
                       "nothing was started.")
                return EXIT_BUSY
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
    p.add_argument("--interval", type=interval_seconds, default=5)
    p.add_argument("--timeout", type=seconds, default=0, help="give up waiting after this many seconds (0: never)")
    p.add_argument("--quiet", action="store_true")
    p = sub.add_parser("cancel")
    p.add_argument("job_id", help="ID returned when you started the job")
    p = sub.add_parser("fetch-video")
    p.add_argument("output")
    p = sub.add_parser("upload", help="send a PNG, JPEG or WebP to the app (kept 24 hours); pass the printed ref as a path")
    p.add_argument("file")
    p.add_argument("--timeout", type=positive_seconds, default=UPLOAD_TIMEOUT,
                   help=f"seconds to wait for the app's answer once the picture is sent (default {UPLOAD_TIMEOUT})")
    p = sub.add_parser("generate-conditioning",
                       help="generate a video from text conditioning made elsewhere (a safetensors file, "
                            "capabilities' external_conditioning): no prompt")
    p.add_argument("file")
    p.add_argument("--size", help="size_profile, e.g. square-medium, landscape-medium")
    p.add_argument("--seconds", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--pi-h3", metavar="NAME", help="a pi-H3 adapter registered in the app (GET /api/loras); "
                                                    "steps default to its own count")
    p.add_argument("--latent-out", metavar="PATH", help="stop at the latents (\"output\": \"latent\"), wait, and "
                                                        "write them here as safetensors; no video")
    p.add_argument("--latent", metavar="PATH", help="start from these latents (a safetensors file, as --latent-out "
                                                    "or encode-media writes) instead of noise; their size and length")
    p.add_argument("--denoise", type=float, help="with --latent: how much is redrawn, above 0 and at most 1 "
                                                 "(default 1; about 0.2 to 0.3 keeps a picture's content)")
    p.add_argument("--gguf-int8-stream", choices=["on", "off"],
                   help="experimental: on makes the int8 weights from the model's Q4_K/Q8_0 GGUF instead of its int8 cache file (the same video), off reads the file (default: the app's setting)")
    p.add_argument("--client-request-id", help="your own ID, so a resend starts nothing new (default: a new UUID)")
    p.add_argument("--wait", action="store_true", help="poll the job until it finishes and print it")
    p.add_argument("--interval", type=interval_seconds, default=5)
    p.add_argument("--timeout", type=seconds, default=0)
    p.add_argument("--quiet", action="store_true")
    p = sub.add_parser("encode-text", help="encode a prompt alone with H3's own text encoder into rows "
                                           "(the file generate-conditioning sends); no video")
    p.add_argument("--prompt")
    p.add_argument("--prompt-file", help="read the prompt from a file (keeps long prompts out of the shell)")
    p.add_argument("--out", metavar="PATH", help="wait and write the rows here as safetensors")
    p.add_argument("--client-request-id", help="your own ID, so a resend starts nothing new (default: a new UUID)")
    p.add_argument("--wait", action="store_true", help="poll the job until it finishes and print it")
    p.add_argument("--interval", type=interval_seconds, default=5)
    p.add_argument("--timeout", type=seconds, default=0)
    p.add_argument("--quiet", action="store_true")
    p = sub.add_parser("decode-latents", help="decode latents (a safetensors file, capabilities' decode) into an MP4 "
                                              "in the project open in the app")
    p.add_argument("file")
    p.add_argument("--client-request-id", help="your own ID, so a resend starts nothing new (default: a new UUID)")
    p.add_argument("--wait", action="store_true", help="poll the job until it finishes and print it")
    p.add_argument("--interval", type=interval_seconds, default=5)
    p.add_argument("--timeout", type=seconds, default=0)
    p.add_argument("--quiet", action="store_true")
    p = sub.add_parser("encode-media", help="encode a video (with its sound) or an image (a still) into latents "
                                            "with the app's VAEs (capabilities' encode_video)")
    p.add_argument("file")
    p.add_argument("--size", help="size profile without -x2 (default: the medium size of the picture's shape)")
    p.add_argument("--seconds", type=int, help="1 to 15 (default: a video's whole length from --start, up to "
                                               "362 frames; an image 5)")
    p.add_argument("--start", type=float, help="seconds into a video (default 0)")
    p.add_argument("--out", metavar="PATH", help="wait and write the latents here as safetensors")
    p.add_argument("--client-request-id", help="your own ID, so a resend starts nothing new (default: a new UUID)")
    p.add_argument("--wait", action="store_true", help="poll the job until it finishes and print it")
    p.add_argument("--interval", type=interval_seconds, default=5)
    p.add_argument("--timeout", type=seconds, default=0)
    p.add_argument("--quiet", action="store_true")
    p = sub.add_parser("fetch-result", help="write a job's result (its MP4, rows or latents) to a file")
    p.add_argument("job_id")
    p.add_argument("output")
    p = sub.add_parser("delete-upload")
    p.add_argument("upload_id")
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
        p.add_argument("--reference", action="append", help="reference path (repeat for several; replaces the list in --json)")
        p.add_argument("--continue-from", help="file name of a project video to continue")
        p.add_argument("--gguf-int8-stream", choices=["on", "off"],
                       help="experimental: on makes the int8 weights from the model's Q4_K/Q8_0 GGUF instead of its int8 cache file (the same video), off reads the file (default: the app's setting)")
        if name == "generate":
            p.add_argument("--client-request-id", help="your own ID, so a resend starts nothing new (default: a new UUID)")
            p.add_argument("--wait", action="store_true", help="poll the job until it finishes and print it")
            p.add_argument("--wait-busy", type=seconds, default=0,
                           help="on 409 while the app is busy, or 503 while it gets ready to update, keep trying for this many seconds")
            p.add_argument("--interval", type=interval_seconds, default=5)
            p.add_argument("--timeout", type=seconds, default=0)
            p.add_argument("--quiet", action="store_true")

    args = parser.parse_args()

    try:
        client = Client(args.url, read_token(args))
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
            print_json(client.post("/api/cancel", {"job_id": args.job_id})[1])
        elif args.command == "fetch-video":
            _, data = client.request("GET", "/api/result/video", raw=True)
            with open(args.output, "wb") as f:
                f.write(data)
            eprint(f"Wrote {len(data)} bytes to {args.output}")
        elif args.command == "upload":
            print_json(client.upload(args.file, timeout=args.timeout))
        elif args.command == "generate-conditioning":
            return cmd_generate_conditioning(client, args)
        elif args.command == "encode-text":
            return cmd_encode_text(client, args)
        elif args.command == "decode-latents":
            return cmd_decode_latents(client, args)
        elif args.command == "encode-media":
            return cmd_encode_media(client, args)
        elif args.command == "fetch-result":
            fetch_result(client, args.job_id, args.output)
        elif args.command == "delete-upload":
            upload_id = args.upload_id.removeprefix("upload:")
            client.request("DELETE", "/api/uploads/" + urllib.parse.quote(upload_id, safe=""))
            print_json({"deleted": upload_id})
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
            print_json(client.post(args.path, body)[1])
        else:
            return cmd_generate(client, args)
    except APIError as err:
        fail_on_api_error(err)
    except (ValueError, OSError) as err:
        eprint(f"Error: {err}")
        return EXIT_ERROR
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
