#!/usr/bin/env python3
"""Compare two external text rows files (Issue #19): the rows ComfyUI sent
(H3CAPP_SAVE_CONDITIONING) with H3cApp's own for the same prompt
(dump_to_rows.py), or any two such files.

  compare_rows.py <a.safetensors> <b.safetensors> [--json out.json]

Prints the row counts, whether the tags and the metadata match, whether the
values are byte-identical, and for the rows both have, each row's cosine
similarity and the relative size of the difference. Different encoder builds
(H3cApp's GGUF, ComfyUI's NVFP4 or BF16) are not expected to match exactly;
the numbers say how close they are. Standard library only.
"""
import json
import math
import struct
import sys

WIDTH = 5120


def read(path):
    with open(path, "rb") as f:
        data = f.read()
    n = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:8 + n])
    body = data[8 + n:]
    e = header["embedding"]
    if e["dtype"] != "BF16" or len(e["shape"]) != 2 or e["shape"][1] != WIDTH:
        raise SystemExit(f"{path}: embedding is not BF16 [rows, {WIDTH}]")
    rows = e["shape"][0]
    raw = body[e["data_offsets"][0]:e["data_offsets"][1]]
    tags = None
    if "tags" in header:
        t = header["tags"]
        tags = body[t["data_offsets"][0]:t["data_offsets"][1]]
    return {"rows": rows, "raw": raw, "tags": tags, "metadata": header.get("__metadata__", {})}


def floats(raw, row):
    bits = struct.unpack(f"<{WIDTH}H", raw[row * WIDTH * 2:(row + 1) * WIDTH * 2])
    return struct.unpack(f"<{WIDTH}f", struct.pack(f"<{WIDTH}I", *(b << 16 for b in bits)))


def main(argv):
    if len(argv) not in (3, 5) or (len(argv) == 5 and argv[3] != "--json"):
        raise SystemExit(__doc__)
    a, b = read(argv[1]), read(argv[2])
    both = min(a["rows"], b["rows"])
    cosines, relative = [], []
    for r in range(both):
        x, y = floats(a["raw"], r), floats(b["raw"], r)
        dot = sum(p * q for p, q in zip(x, y))
        nx, ny = math.sqrt(sum(p * p for p in x)), math.sqrt(sum(q * q for q in y))
        nd = math.sqrt(sum((p - q) ** 2 for p, q in zip(x, y)))
        cosines.append(dot / (nx * ny) if nx and ny else float("nan"))
        relative.append(nd / nx if nx else float("nan"))
    ones = lambda f: f["tags"] is None or set(f["tags"]) <= {1}
    result = {
        "rows": [a["rows"], b["rows"]],
        "metadata_same": a["metadata"] == b["metadata"],
        "tags_all_text": [ones(a), ones(b)],
        "values_identical": a["rows"] == b["rows"] and a["raw"] == b["raw"],
        "compared_rows": both,
        "cosine_min": min(cosines) if cosines else None,
        "cosine_mean": sum(cosines) / both if both else None,
        "cosine_first_row": cosines[0] if cosines else None,
        "relative_difference_mean": sum(relative) / both if both else None,
        "relative_difference_max": max(relative) if relative else None,
        "rows_below_cosine_0_99": [i for i, c in enumerate(cosines) if c < 0.99],
    }
    print(json.dumps(result, indent=1))
    if len(argv) == 5:
        with open(argv[4], "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
