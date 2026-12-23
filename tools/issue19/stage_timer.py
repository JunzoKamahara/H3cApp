#!/usr/bin/env python3
"""Records how long a running H3cApp generation spends in each stage, from
GET /api/status (`stage_title`, `stage_detail`, `phase`), with the free memory
(memory_pressure) and swap in use (sysctl vm.swapusage) every 2 seconds.

    python3 stage_timer.py --job JOB_ID [--out stages.json]

Waits for the job to start, follows it to its end and writes one JSON file:
the stage changes with their times, each stage's total seconds, and the
memory samples. Importable: StageTimer(token).follow(job_id).
"""
import argparse, json, os, re, subprocess, sys, time, urllib.request

URL = "http://127.0.0.1:8420"
TOKEN_FILE = os.path.expanduser("~/Library/Application Support/H3cApp/api-token")
DONE = {"completed", "failed", "cancelled", "interrupted"}


def memory_sample():
    free = swap = None
    try:
        out = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True, timeout=5).stdout
        m = re.search(r"free percentage:\s*(\d+)%", out)
        free = int(m.group(1)) if m else None
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=5).stdout
        m = re.search(r"used = ([\d.]+)M", out)
        swap = float(m.group(1)) if m else None
    except (OSError, subprocess.SubprocessError):
        pass
    return free, swap


class StageTimer:
    def __init__(self, token=None, base_url=URL, interval=0.25):
        self.token = token or open(TOKEN_FILE).read().strip()
        self.base_url, self.interval = base_url, interval

    def get(self, path):
        req = urllib.request.Request(self.base_url + path, headers={"Authorization": f"Bearer {self.token}"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())

    def follow(self, job_id, limit=3600):
        start = time.time()
        changes, memory, last, last_mem, job = [], [], None, 0.0, {}
        while time.time() - start < limit:
            now = time.time()
            if now - last_mem >= 2:
                free, swap = memory_sample()
                memory.append({"t": round(now - start, 2), "free_percent": free, "swap_mib": swap})
                last_mem = now
            try:
                status = self.get("/api/status")
                job = self.get(f"/api/jobs/{job_id}")
            except OSError:
                time.sleep(self.interval)
                continue
            key = (status.get("phase"), status.get("stage_title"), status.get("stage_detail"))
            if status.get("is_generating") and key != last:
                changes.append({"t": round(now - start, 3), "phase": key[0], "title": key[1], "detail": key[2]})
                last = key
            if job.get("state") in DONE:
                changes.append({"t": round(time.time() - start, 3), "phase": "end", "title": job["state"],
                                "detail": None})
                break
            time.sleep(self.interval)
        totals = {}
        for a, b in zip(changes, changes[1:]):
            totals[a["title"] or "?"] = round(totals.get(a["title"] or "?", 0) + b["t"] - a["t"], 2)
        frees = [m["free_percent"] for m in memory if m["free_percent"] is not None]
        swaps = [m["swap_mib"] for m in memory if m["swap_mib"] is not None]
        return {"job_id": job_id, "state": job.get("state"), "changes": changes, "stage_seconds": totals,
                "free_percent_min": min(frees) if frees else None,
                "swap_mib_min": min(swaps) if swaps else None, "swap_mib_max": max(swaps) if swaps else None,
                "memory": memory}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--out")
    ap.add_argument("--url", default=URL)
    a = ap.parse_args()
    result = StageTimer(base_url=a.url).follow(a.job)
    text = json.dumps(result, ensure_ascii=False, indent=1)
    if a.out:
        open(a.out, "w").write(text)
    print(json.dumps(result["stage_seconds"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
