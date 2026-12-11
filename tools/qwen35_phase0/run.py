#!/usr/bin/env python3
"""Q0 of docs/plans/QWEN35_ENCODER_PLAN.ja.md: the generations, through the
engine's CLI (build/bin/h3_generate_cli), set up as the app's "Fast, int8
cache" mode sets the engine up (tools/perf/p0_run.sh).

  run.py dump [ids...]            every case once at 2 steps and 9 frames with
                                  H3_TEXT_INPUT_DUMP: <out>/<id>/ gets what the
                                  text encoder was given and the 32B's rows
  run.py gen <variant> [ids...]   the full generation of each case.
                                  <variant> is 32b (H3's own text encoder) or
                                  the tag of rows encode.py wrote
                                  (<out>/<id>/rows_<tag>.safetensors)
  run.py few <sampler> <variant> [ids...]
                                  the same under cases.json's few_step entry
                                  (pi_h3_4, hyperflow_6)

Q0_SEED=<n> makes the same generations with another seed, as <name>_s<n>.

<out> is $Q0_OUT (default ~/H3cApp-models/qwen35/q0). A generation that
already has its .mp4 is skipped. Run nothing else on the GPU meanwhile.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.environ.get("Q0_OUT", os.path.expanduser("~/H3cApp-models/qwen35/q0"))
SUPPORT = os.path.expanduser("~/Library/Application Support/H3cApp")
# Variants whose rows the engine computes itself (plan Q1), not a file.
W = "~/H3cApp-models/qwen35/"
ENGINE = {
    "ev2": {"H3_TEXT_PROJECTION": W + "adapter/minimax_h3_qwen3.5_9b_projection_v2.safetensors",
            "H3_TEXT_PROJECTION_ENCODER": W + "Qwen3.5-9B",
            "H3_TEXT_PROJECTION_LORA": W + "adapter/minimax_h3_qwen3.5_9b_lora_v2.safetensors"},
    "ev2mlx4": {"H3_TEXT_PROJECTION": W + "adapter/minimax_h3_qwen3.5_9b_projection_v2.safetensors",
                "H3_TEXT_PROJECTION_ENCODER": W + "mlx4",
                "H3_TEXT_PROJECTION_LORA": W + "adapter/minimax_h3_qwen3.5_9b_lora_v2.safetensors"},
    "epk9": {"H3_TEXT_PROJECTION": W + "pk/qwen3.5/minimax_h3_32b_pk_ridge_qwen3.5_9b.safetensors",
             "H3_TEXT_PROJECTION_ENCODER": W + "Qwen3.5-9B"},
    # The published key (kamahara/Qwen3-VL-PK-MiniMax-H3), as the app uses it.
    "epk4b": {"H3_TEXT_PROJECTION": W + "publish/draft/qwen3-vl/minimax_h3_32b_pk_ridge_qwen3vl_4b.safetensors",
              "H3_TEXT_PROJECTION_ENCODER": W + "Qwen3-VL-4B"},
    "epk4b4": {"H3_TEXT_PROJECTION": W + "publish/draft/qwen3-vl/minimax_h3_32b_pk_ridge_4layer_qwen3vl_4b.safetensors",
               "H3_TEXT_PROJECTION_ENCODER": W + "Qwen3-VL-4B"},
    "epk2b": {"H3_TEXT_PROJECTION": W + "publish/draft/qwen3-vl/minimax_h3_32b_pk_ridge_qwen3vl_2b.safetensors",
              "H3_TEXT_PROJECTION_ENCODER": W + "Qwen3-VL-2B"},
    "evl4b28": {"H3_TEXT_PROJECTION": W + "m4/round2/keys/vl4b_L28.safetensors",
                "H3_TEXT_PROJECTION_ENCODER": W + "Qwen3-VL-4B"},
}
MODEL = os.environ.get("Q0_MODEL", SUPPORT + "/Imported/MiniMax-H3 GGUF")
CACHE = os.environ.get("Q0_CACHE", SUPPORT + "/cache/B1596340-9D23-4162-8168-FA732395DFC3")
CLI = os.environ.get("Q0_CLI", os.path.join(ROOT, "build/bin/h3_generate_cli"))
SPEC = json.load(open(os.path.join(HERE, "cases.json")))


def power():
    battery = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return battery.splitlines()[0].replace("'", "") if battery else "?"


def run(case, name, variant, overrides=None, dump=False):
    overrides = overrides or {}
    directory = os.path.join(OUT, case["id"])
    os.makedirs(directory, exist_ok=True)
    seed = case["seed"]
    if os.environ.get("Q0_SEED") and not dump:   # another seed: <name>_s<seed>.mp4
        seed = int(os.environ["Q0_SEED"])
        name = "%s_s%d" % (name, seed)
    video = os.path.join(directory, name + ".mp4")
    if os.path.exists(video) and not dump:
        print("skip", video)
        return True
    settings = dict(SPEC["defaults"])
    settings.update({key: case[key] for key in ("frames", "steps") if key in case})
    settings.update({key: overrides[key] for key in ("frames", "steps") if key in overrides})
    references = case.get("references", [])
    overrides = {key: os.path.expanduser(value) if key in ("model", "lora") else value
                 for key, value in overrides.items()}
    model = overrides.get("model", MODEL)
    env = dict(os.environ)
    env.update({
        "H3SPIKE_WIDTH": str(settings["width"]), "H3SPIKE_HEIGHT": str(settings["height"]),
        "H3SPIKE_FRAMES": str(settings["frames"]), "H3SPIKE_STEPS": str(settings["steps"]),
        "H3SPIKE_SEED": str(seed), "H3_QWEN_PREFETCH_DEPTH": "1",
        "H3_MEMORY_LIMIT_GIB": "22", "H3_PROFILE": "1"})
    if "model" in overrides:
        env["H3SPIKE_SSD"] = "1"
    else:
        env["H3_ATTENTION_CACHE"] = os.path.join(
            CACHE, "dit_int8_v2_ref2va.cache" if references else "dit_int8_v2.cache")
        env["H3_INT8_STREAM_MLP"] = "1"
    inputs = os.path.join(OUT, "inputs")
    if "first" in case:
        env["H3SPIKE_FIRST_FRAME"] = os.path.join(inputs, case["first"])
    if "last" in case:
        env["H3SPIKE_LAST_FRAME"] = os.path.join(inputs, case["last"])
    if references:
        env["H3SPIKE_REF_IMAGES"] = ";".join(os.path.join(inputs, name_) for name_ in references)
    if "lora" in overrides:
        env["H3SPIKE_LORA"] = overrides["lora"]
    rows = None
    if dump:
        env["H3_TEXT_INPUT_DUMP"] = directory
    elif variant in ENGINE:
        env.update({key: os.path.expanduser(value) for key, value in ENGINE[variant].items()})
    elif variant != "32b":
        rows = os.path.join(directory, "rows_%s.safetensors" % variant)
        if not os.path.exists(rows):
            print("missing", rows)
            return False
        env["H3_TEXT_ROWS_FILE"] = rows
    record = {"case": case["id"], "name": name, "variant": variant, "prompt": case["prompt"],
              "settings": settings, "seed": seed, "model": model,
              "references": references, "first": case.get("first"), "last": case.get("last"),
              "lora": overrides.get("lora"), "rows": rows,
              "commit": subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"],
                                       capture_output=True, text=True).stdout.strip(),
              "power_before": power()}
    started = time.time()
    log = os.path.join(directory, name + ".log")
    target = os.path.join(directory, name + ".part.mp4")
    with open(log, "w") as stream:
        status = subprocess.run([CLI, model, target, case["prompt"]], env=env,
                                stdout=stream, stderr=subprocess.STDOUT).returncode
    record.update({"exit_status": status, "wall_seconds": round(time.time() - started, 1),
                   "power_after": power()})
    ok = status == 0 and os.path.exists(target)
    if ok and dump:
        os.remove(target)
    elif ok:
        os.rename(target, video)
    json.dump(record, open(os.path.join(directory, name + ".json"), "w"), indent=1,
              ensure_ascii=False)
    print("%s %s: %s in %.0f s" % (case["id"], name, "ok" if ok else "FAILED (%s)" % log,
                                   record["wall_seconds"]), flush=True)
    return ok


def selected(ids):
    cases = SPEC["cases"]
    return [case for case in cases if not ids or case["id"] in ids]


def main():
    command = sys.argv[1]
    if command == "dump":
        for case in selected(sys.argv[2:]):
            run(case, "dump", "32b", {"frames": 9, "steps": 2}, dump=True)
    elif command == "gen":
        variant = sys.argv[2]
        for case in selected(sys.argv[3:]):
            run(case, variant, variant)
    elif command == "few":
        sampler, variant = sys.argv[2], sys.argv[3]
        overrides = SPEC["few_step"][sampler]
        for case in selected(sys.argv[4:]):
            run(case, "%s_%s" % (sampler, variant), variant, overrides)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
