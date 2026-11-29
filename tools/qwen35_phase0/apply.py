#!/usr/bin/env python3
"""Text rows from a small Qwen3-VL and a matrix fit.py wrote, for the cases
of cases.json that have no picture, in the form run.py reads
(<out>/<id>/rows_<tag>.safetensors).

    apply.py --model <Qwen3-VL folder> --key <key.safetensors> --tag <name>
             --rows <dir of the 32B's rows> [--device mps] <id> [<id> ...]

The token IDs and the 32B's rows to compare with are those of
<rows dir>/q0_<id>.safetensors (build/bin/h3_text_rows_batch). The layers
and the handling of <d>, </d> are the key's (its metadata).
"""
import argparse
import json
import os

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("Q0_OUT", os.path.expanduser("~/H3cApp-models/qwen35/q0"))
OPEN, CLOSE = 151669, 151670


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("cases", nargs="+")
    args = parser.parse_args()

    with safe_open(args.key, "pt") as f:
        described = f.metadata()
        key = {name: f.get_tensor(name).float() for name in f.keys()}
    layers = json.loads(described["layers"])
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16)
    model.to(args.device).eval()
    assert int(described["depth"]) == model.config.text_config.num_hidden_layers, "the key is another model's"
    swap = {}
    if described["tags"] == "quotes":
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        swap = {OPEN: tokenizer.encode("“", add_special_tokens=False)[0],
                CLOSE: tokenizer.encode("”", add_special_tokens=False)[0]}
    spec = {case["id"]: case for case in json.load(open(os.path.join(HERE, "cases.json")))["cases"]}
    for case in args.cases:
        if any(spec[case].get(name) for name in ("references", "first", "last")):
            print(case, "has pictures: skipped")
            continue
        directory = os.path.join(OUT, case)
        os.makedirs(directory, exist_ok=True)
        with safe_open(os.path.join(args.rows, "q0_%s.safetensors" % case), "pt") as f:
            ids, reference = f.get_tensor("ids").tolist(), f.get_tensor("embedding").float()
        input_ids = torch.tensor([[swap.get(v, v) for v in ids]], device=args.device)
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                        use_cache=False, output_hidden_states=True, logits_to_keep=1)
        hidden = torch.cat([out.hidden_states[v][0].float().cpu() for v in layers], dim=-1)
        rows = ((hidden - key["mean_in"]) / key["std_in"]) @ key["W"] * key["std_out"] + key["mean_out"]
        rows[0] = key["sink_out"]
        similar = torch.nn.functional.cosine_similarity(rows[1:], reference[1:], dim=-1)
        save_file({"embedding": rows.to(torch.bfloat16).contiguous(),
                   "tags": torch.ones(len(ids), dtype=torch.uint8)},
                  os.path.join(directory, "rows_%s.safetensors" % args.tag))
        record = {"tag": args.tag, "key": os.path.basename(args.key), "key_metadata": described,
                  "rows": len(ids), "cosine_median": round(similar.median().item(), 4),
                  "cosine_p10": round(similar.quantile(0.1).item(), 4) if len(ids) > 2 else None,
                  "cosine_min": round(similar.min().item(), 4),
                  "first_row_norm": round(rows[0].norm().item(), 1),
                  "first_row_norm_32b": round(reference[0].norm().item(), 1)}
        json.dump(record, open(os.path.join(directory, "rows_%s.json" % args.tag), "w"), indent=1)
        print(case, json.dumps({k: record[k] for k in ("rows", "cosine_median", "cosine_p10", "cosine_min")}),
              flush=True)


if __name__ == "__main__":
    main()
