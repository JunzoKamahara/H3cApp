#!/usr/bin/env python3
"""Phase 0 of docs/plans/PROMPT_PLAN.ja.md: have the Claude API rewrite short
requests into H3's Context-IR form, put the prompt together the way the app
will, and check it.

    tools/prompt_phase0/enhance.py write  [--variants full,short] [--levels ...]
    tools/prompt_phase0/enhance.py report

The API key comes from ANTHROPIC_API_KEY, or else from the Keychain item
"H3cApp Claude API test" (account claude-api-test). It is handed to curl on
its standard input and is never written to a file, an argument or the output.
Results go under --out (default ~/H3cApp-models/prompt-p0/text): this
repository's folder is synced, so run outputs stay out of it.

Standard library and curl only (the system Python is 3.9).
"""
import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2026-10-21"
# A policy decline is re-run on the fallback the API picks, inside the call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
KEYCHAIN_SERVICE = "H3cApp Claude API test"
KEYCHAIN_ACCOUNT = "claude-api-test"
DEFAULT_OUT = os.path.expanduser("~/H3cApp-models/prompt-p0/text")
DEFAULT_GUIDE = os.path.expanduser(
    "~/H3cApp-models/prompt-p0/guides/VIDEO_PROMPT_WRITING_GUIDE_base_en.md")
LEVELS = ("minimal", "standard", "creative")
FIELDS = ("integrated_multimodal_description", "overall_soundscape",
          "non_diegetic_music")

SCHEMA = {
    "type": "object",
    "properties": {
        "integrated_multimodal_description": {"type": "string"},
        "overall_soundscape": {"type": "string"},
        "non_diegetic_music": {"type": "string"},
        "summary_ja": {"type": "string"},
    },
    "required": ["integrated_multimodal_description", "overall_soundscape",
                 "non_diegetic_music", "summary_ja"],
    "additionalProperties": False,
}


def api_key():
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if key:
        return key
    found = subprocess.run(
        ["security", "find-generic-password", "-a", KEYCHAIN_ACCOUNT,
         "-s", KEYCHAIN_SERVICE, "-w"], capture_output=True, text=True)
    if found.returncode != 0 or not found.stdout.strip():
        sys.exit("no API key: set ANTHROPIC_API_KEY or add the Keychain item "
                 "'%s'" % KEYCHAIN_SERVICE)
    return found.stdout.strip()


def post(body, key, timeout=600):
    """POST /v1/messages through curl. Returns (HTTP status, parsed JSON).

    The headers, the key among them, go to curl as a config on its standard
    input, so the key is in no argument list and no file."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                     encoding="utf-8") as handle:
        json.dump(body, handle, ensure_ascii=False)
        body_path = handle.name
    config = "\n".join([
        'url = "%s"' % API_URL,
        'header = "content-type: application/json"',
        'header = "x-api-key: %s"' % key,
        'header = "anthropic-version: %s"' % API_VERSION,
        'header = "anthropic-beta: %s"' % FALLBACK_BETA,
        'data-binary = "@%s"' % body_path,
        "silent", "show-error",
        "max-time = %d" % timeout,
        'write-out = "\\n%{http_code}"',
    ]) + "\n"
    try:
        done = subprocess.run(["curl", "--config", "-"], input=config,
                              capture_output=True, text=True)
    finally:
        os.unlink(body_path)
    if done.returncode != 0:
        return 0, {"error": {"type": "curl", "message": done.stderr.strip()}}
    text, _, status = done.stdout.rpartition("\n")
    try:
        return int(status), json.loads(text)
    except ValueError:
        return int(status or 0), {"error": {"type": "not_json",
                                            "message": text[:300]}}


def post_with_retries(body, key):
    """408/409/429/5xx and connection failures are tried again, as the SDKs do."""
    delay = 5.0
    for attempt in range(5):
        status, reply = post(body, key)
        if status == 200:
            return status, reply
        if status not in (0, 408, 409, 429) and status < 500:
            return status, reply
        time.sleep(delay)
        delay *= 2
    return status, reply


def system_text(variant, guide_path):
    with open(os.path.join(HERE, "addendum.md"), encoding="utf-8") as handle:
        addendum = handle.read()
    if variant == "full":
        with open(guide_path, encoding="utf-8") as handle:
            base = handle.read()
    else:
        with open(os.path.join(HERE, "short_instruction.md"),
                  encoding="utf-8") as handle:
            base = handle.read()
    return base.rstrip() + "\n\n" + addendum


def user_text(case, level):
    return ("mode: %s\nclip length: %d seconds\nlevel: %s\n\nThe user's text:\n%s"
            % (case["mode"], case["seconds"], level, case["prompt"]))


def request_body(case, level, system, model, effort):
    return {
        "model": model,
        "max_tokens": 16000,
        # The instruction is the same for every case: cached after the first.
        "system": [{"type": "text", "text": system,
                    "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": user_text(case, level)}],
        "output_config": {
            "effort": effort,
            "format": {"type": "json_schema", "schema": SCHEMA},
        },
        "fallbacks": "default",
    }


# --- what the app will do with the four strings ---------------------------

SHOT = re.compile(r"\[Shot (\d+)\]")
CUT = re.compile(r"\[Shot (\d+)\]\s*At (\d{2}):(\d{2})\.(\d{3})\b")
SPOKEN = re.compile(r"<d>(.*?)</d>", re.S)
LANGUAGE_TAG = re.compile(r"\s*\[[A-Z][A-Za-z -]*\]")
CJK = re.compile(r"[぀-ヿ㐀-鿿＀-￯]")


def alignment_line(mode, shots, seconds):
    """The fixed first line of each mode (docs/plans/PROMPT_PLAN.ja.md 2.1)."""
    if mode == "i2va":
        return ("For the target video, at 0.00 seconds into the target video, "
                "<Picture 1> (from [Shot 1]) is fully referenced.")
    if mode == "fl2va":
        return ("How the reference pictures align with the target video — "
                "Picture 1 (from Shot 1) aligns with the 0.00-second mark of "
                "the target video; Picture 2 (from Shot %d) aligns with the "
                "%.2f-second mark of the target video." % (shots, seconds))
    if mode == "l2va":
        return ("How the reference pictures align with the target video — "
                "<Picture 1> (from [Shot %d]) aligns with the %.2f-second mark "
                "of the target video." % (shots, seconds))
    return None


def assemble(case, fields):
    description = fields["integrated_multimodal_description"].strip()
    shots = max(1, len(SHOT.findall(description)))
    parts = []
    line = alignment_line(case["mode"], shots, float(case["seconds"]))
    if line:
        parts.append(line)
    parts.append("integrated_multimodal_description: " + description)
    parts.append("overall_soundscape: " + fields["overall_soundscape"].strip())
    parts.append("non_diegetic_music: " + fields["non_diegetic_music"].strip())
    return "\n\n".join(parts)


def sentences(text):
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s])


def check(case, level, fields):
    """The app-side checks of 3.5. Returns the names of the ones that fail."""
    failed = []
    description = fields["integrated_multimodal_description"].strip()
    numbers = [int(n) for n in SHOT.findall(description)]
    if not description.startswith("[Shot 1]"):
        failed.append("starts_with_shot_1")
    if numbers != list(range(1, len(numbers) + 1)):
        failed.append("shot_numbers")
    cuts = [(int(n), int(m) * 60 + int(s) + int(ms) / 1000.0)
            for n, m, s, ms in CUT.findall(description)]
    if [n for n, _ in cuts] != list(range(2, len(numbers) + 1)):
        failed.append("cut_time_missing")
    times = [t for _, t in cuts]
    if any(b <= a for a, b in zip(times, times[1:])):
        failed.append("cut_times_not_increasing")
    if any(t <= 0 or t >= case["seconds"] for t in times):
        failed.append("cut_time_outside_clip")
    spoken = SPOKEN.findall(description)
    for line in case.get("dialogue", []):
        if not any(line in s for s in spoken):
            failed.append("dialogue_not_verbatim")
            break
    if any(not LANGUAGE_TAG.match(s) for s in spoken):
        failed.append("dialogue_language_tag")
    for text in case.get("screen_text", []):
        if '"%s"' % text not in description:
            failed.append("screen_text_not_verbatim")
            break
    for name in FIELDS:
        if any(label + ":" in fields[name] for label in FIELDS):
            failed.append("field_label_inside")
            break
    # English outside spoken lines and quoted text.
    prose = re.sub(r'"[^"\n]*"', "", SPOKEN.sub("", " ".join(
        fields[name] for name in FIELDS)))
    if CJK.search(prose):
        failed.append("not_english_outside_quotes")
    if not fields["overall_soundscape"].strip():
        failed.append("soundscape_empty")
    elif sentences(fields["overall_soundscape"]) > 4:
        failed.append("soundscape_over_4_sentences")
    music = fields["non_diegetic_music"].strip()
    if not music:
        failed.append("music_empty")
    elif music != "N/A" and sentences(music) > 3:
        failed.append("music_over_3_sentences")
    if level == "minimal" and len(numbers) > 1:
        failed.append("minimal_has_cuts")
    if case["mode"] == "fl2va" and len(numbers) > 1:
        failed.append("fl2va_has_cuts")
    if not CJK.search(fields.get("summary_ja", "")):
        failed.append("summary_not_japanese")
    return failed


# --- commands --------------------------------------------------------------

def write_one(case, level, variant, system, arguments, key):
    folder = os.path.join(arguments.out, variant)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "%s_%s.json" % (case["id"], level))
    if os.path.exists(path) and not arguments.redo:
        return path, "kept"
    began = time.time()
    status, reply = post_with_retries(
        request_body(case, level, system, arguments.model, arguments.effort),
        key)
    record = {
        "case": case, "level": level, "variant": variant,
        "requested_model": arguments.model, "effort": arguments.effort,
        "seconds_taken": round(time.time() - began, 1), "http_status": status,
    }
    if status != 200:
        record["error"] = reply.get("error", reply)
    else:
        record["model"] = reply.get("model")
        record["stop_reason"] = reply.get("stop_reason")
        record["usage"] = reply.get("usage")
        text = "".join(block.get("text", "") for block in reply.get("content", [])
                       if block.get("type") == "text")
        if reply.get("stop_reason") == "refusal":
            record["error"] = {"type": "refusal",
                               "details": reply.get("stop_details")}
        else:
            try:
                fields = json.loads(text)
                record["fields"] = fields
                record["prompt"] = assemble(case, fields)
                record["failed_checks"] = check(case, level, fields)
            except (ValueError, KeyError) as problem:
                record["error"] = {"type": "bad_output", "message": str(problem),
                                   "text": text[:2000]}
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2)
    return path, "error" if "error" in record else "ok"


def load_cases(arguments):
    with open(os.path.join(HERE, "cases.json"), encoding="utf-8") as handle:
        cases = json.load(handle)["cases"]
    if arguments.cases:
        wanted = set(arguments.cases.split(","))
        cases = [case for case in cases if case["id"] in wanted]
    return cases


def command_write(arguments):
    key = api_key()
    cases = load_cases(arguments)
    jobs = []
    for variant in arguments.variants.split(","):
        system = system_text(variant, arguments.guide)
        for case in cases:
            for level in arguments.levels.split(","):
                jobs.append((case, level, variant, system))
    with concurrent.futures.ThreadPoolExecutor(arguments.jobs) as pool:
        futures = [pool.submit(write_one, case, level, variant, system,
                               arguments, key)
                   for case, level, variant, system in jobs]
        for future in concurrent.futures.as_completed(futures):
            path, outcome = future.result()
            print("%-5s %s" % (outcome, os.path.relpath(path, arguments.out)),
                  flush=True)


def command_report(arguments):
    rows = {}
    for variant in sorted(os.listdir(arguments.out)):
        folder = os.path.join(arguments.out, variant)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".json"):
                continue
            with open(os.path.join(folder, name), encoding="utf-8") as handle:
                record = json.load(handle)
            rows.setdefault((variant, record["level"]), []).append(record)
    lines = ["| variant | level | written | errors | all checks pass | "
             "failed checks (count) | prompt chars (mean) | seconds (mean) | "
             "input tok | cache read | cache write | output tok |",
             "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for (variant, level), records in sorted(
            rows.items(), key=lambda item: (item[0][0], LEVELS.index(item[0][1]))):
        good = [r for r in records if "error" not in r]
        counts = {}
        for record in good:
            for name in record["failed_checks"]:
                counts[name] = counts.get(name, 0) + 1
        usage = [r.get("usage") or {} for r in records]
        total = lambda name: sum(u.get(name) or 0 for u in usage)
        lines.append("| %s | %s | %d | %d | %d | %s | %d | %.1f | %d | %d | %d | %d |" % (
            variant, level, len(records), len(records) - len(good),
            sum(1 for r in good if not r["failed_checks"]),
            ", ".join("%s (%d)" % item for item in sorted(counts.items())) or "-",
            sum(len(r["prompt"]) for r in good) / max(1, len(good)),
            sum(r["seconds_taken"] for r in records) / max(1, len(records)),
            total("input_tokens"), total("cache_read_input_tokens"),
            total("cache_creation_input_tokens"), total("output_tokens")))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(arguments.out, "report.md"), "w",
              encoding="utf-8") as handle:
        handle.write(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("write", "report"))
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--guide", default=DEFAULT_GUIDE,
                        help="the official base guide (not kept in this repository)")
    parser.add_argument("--variants", default="full,short",
                        help="full: the official guide; short: short_instruction.md")
    parser.add_argument("--levels", default=",".join(LEVELS))
    parser.add_argument("--cases", default="", help="case ids, comma separated")
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--redo", action="store_true",
                        help="write again what is already there")
    arguments = parser.parse_args()
    if arguments.command == "write":
        command_write(arguments)
    else:
        command_report(arguments)


if __name__ == "__main__":
    main()
