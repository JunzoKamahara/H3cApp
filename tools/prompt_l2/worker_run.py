#!/usr/bin/env python3
"""L2 of docs/plans/PROMPT_PLAN.ja.md: the native worker (h3_llm_worker) writes
the phase 0 items, as L0's transformers run did, and is checked for what a
helper app needs from it: start, answer one request at a time, cancel,
exit, and its memory along the way.

    python3 tools/prompt_l2/worker_run.py --worker <h3_llm_worker> \
        --model-dir <Qwen3-VL-4B-Instruct> --name qwen3vl-4b-native

Writes records like local_write.py's under --out/<name>/<variant>/ (so
tools/prompt_l0/compare.py lists them beside the others) and a summary,
<name>-worker.json: load time, footprint after load and after each request,
the cancel and exit checks, and the process's peak memory (/usr/bin/time).
No repair turn: the worker takes one system and one user message, so a
reply that is not JSON counts as "no JSON". Standard library only.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "prompt_phase0"))
sys.path.insert(0, os.path.join(HERE, "..", "prompt_l0"))
import enhance  # noqa: E402
import local_write  # noqa: E402

DEFAULT_OUT = os.path.expanduser("~/H3cApp-models/prompt-l0/text")


class Worker:
    def __init__(self, binary, model_dir, capacity):
        self.process = subprocess.Popen(
            ["/usr/bin/time", "-l", binary, "--model", model_dir, "--capacity", str(capacity)],
            cwd=os.path.dirname(binary), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1)
        self.began = time.time()
        self.ready = self.read()
        self.ready["wall_to_ready"] = round(time.time() - self.began, 2)

    def send(self, message):
        self.process.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
        self.process.stdin.flush()

    def read(self):
        line = self.process.stdout.readline()
        if not line:
            raise SystemExit("the worker stopped: %s" % self.process.stderr.read()[-2000:])
        return json.loads(line)

    def until(self, event, request_id=None):
        seen = []
        while True:
            message = self.read()
            seen.append(message)
            if message["event"] in (event, "error") and (request_id is None or message.get("id") == request_id):
                return message, seen

    def close(self):
        began = time.time()
        self.send({"type": "exit"})
        bye, _ = self.until("bye")
        self.process.stdin.close()
        self.process.wait(timeout=60)
        stderr = self.process.stderr.read()
        peak = re.search(r"(\d+)\s+peak memory footprint", stderr)
        rss = re.search(r"(\d+)\s+maximum resident set size", stderr)
        return {"bye": bye["event"], "exit_code": self.process.returncode,
                "seconds_to_exit": round(time.time() - began, 2),
                "peak_footprint_bytes": int(peak.group(1)) if peak else None,
                "max_rss_bytes": int(rss.group(1)) if rss else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--worker", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--variants", default="short")
    parser.add_argument("--levels", default=",".join(enhance.LEVELS))
    parser.add_argument("--cases", default="")
    parser.add_argument("--modes", default="")
    parser.add_argument("--guide", default=enhance.DEFAULT_GUIDE)
    parser.add_argument("--capacity", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--max-new", type=int, default=1536)
    arguments = parser.parse_args()
    binary = os.path.abspath(os.path.expanduser(arguments.worker))
    worker = Worker(binary, arguments.model_dir, arguments.capacity)
    print("ready:", worker.ready, flush=True)
    summary = {"name": arguments.name, "ready": worker.ready, "requests": []}

    # cancel: a long creative request, cancelled after its first progress event
    with open(os.path.join(HERE, "..", "prompt_phase0", "cases.json"), encoding="utf-8") as handle:
        all_cases = json.load(handle)["cases"]
    probe = all_cases[0]
    system = enhance.system_text("short", arguments.guide) + local_write.JSON_RULE
    worker.send({"type": "generate", "id": "cancel-probe", "system": system,
                 "user": enhance.user_text(probe, "creative"), "max_new": 1536,
                 "temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 3})
    sent = time.time()
    worker.until("progress", "cancel-probe")
    worker.send({"type": "cancel", "id": "cancel-probe"})
    result, _ = worker.until("result", "cancel-probe")
    summary["cancel"] = {"stop": result.get("stop"), "tokens": result.get("tokens"),
                         "seconds": round(time.time() - sent, 2)}
    print("cancel:", summary["cancel"], flush=True)

    cases = [c for c in all_cases if not arguments.modes or c["mode"] in arguments.modes.split(",")]
    if arguments.cases:
        cases = [c for c in cases if c["id"] in arguments.cases.split(",")]
    index = 0
    for variant in arguments.variants.split(","):
        system = enhance.system_text(variant, arguments.guide) + local_write.JSON_RULE
        folder = os.path.join(arguments.out, arguments.name, variant)
        os.makedirs(folder, exist_ok=True)
        for case in cases:
            for level in arguments.levels.split(","):
                index += 1
                seed = arguments.seed + 10 * index
                request_id = "%s_%s_%s" % (variant, case["id"], level)
                began = time.time()
                worker.send({"type": "generate", "id": request_id, "system": system,
                             "user": enhance.user_text(case, level), "max_new": arguments.max_new,
                             "temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": seed})
                result, _ = worker.until("result", request_id)
                wall = round(time.time() - began, 2)
                record = {"case": case, "level": level, "variant": variant, "model": arguments.name,
                          "engine": "h3_llm_worker", "seed": seed, "seconds_taken": wall,
                          "worker": {k: result.get(k) for k in ("stop", "prompt_tokens", "tokens",
                                                                "prefill_seconds", "decode_seconds",
                                                                "footprint_bytes", "message")}}
                if result["event"] == "error":
                    record["error"] = {"type": "worker", "message": result.get("message")}
                else:
                    fields, note = local_write.parse(result["text"])
                    record["json_first_try"] = fields is not None
                    record["text"] = result["text"]
                    if fields is None:
                        record["error"] = {"type": "bad_output", "parse": note, "stop": result["stop"]}
                    else:
                        record["fields"] = fields
                        record["prompt"] = enhance.assemble(case, fields)
                        record["failed_checks"] = enhance.check(case, level, fields)
                with open(os.path.join(folder, "%s_%s.json" % (case["id"], level)), "w", encoding="utf-8") as handle:
                    json.dump(record, handle, ensure_ascii=False, indent=2)
                summary["requests"].append(dict(record["worker"], id=request_id, wall_seconds=wall,
                                                outcome="error" if "error" in record else
                                                ("ok" if not record["failed_checks"] else
                                                 "fail " + ",".join(record["failed_checks"]))))
                print("%s %-28s %6.1f s %4s tok  %s" % (time.strftime("%H:%M:%S"), request_id, wall,
                      result.get("tokens"), summary["requests"][-1]["outcome"]), flush=True)
    summary["exit"] = worker.close()
    print("exit:", summary["exit"], flush=True)
    with open(os.path.join(arguments.out, "%s-worker.json" % arguments.name), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
