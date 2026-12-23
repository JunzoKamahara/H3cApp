#!/usr/bin/env python3
"""Turn an H3_TEXT_INPUT_DUMP folder into the external text rows file H3cApp
takes (Issue #19): safetensors with `embedding` BF16 [rows, 5120], `tags`
U8 [rows] and the format's __metadata__.

  dump_to_rows.py <dump folder> <out.safetensors> [--no-tags]

Reads rows.bf16, tags.u8 and inputs.txt only (not prompt.txt). The dump
must come from H3's own text encoder (Qwen3-VL-32B), text only: the
source_profile written is the 32B's, and picture rows (tag 0) are refused.
Standard library only.
"""
import json
import struct
import sys
from pathlib import Path

WIDTH = 5120
METADATA = {
    "format_version": "1",
    "target_space": "minimax-h3-text-5120-pre-refiner",
    "source_profile": "qwen3-vl-32b-l50-pre-final-norm",
    "modality": "text",
}


def main(argv):
    if len(argv) not in (3, 4) or (len(argv) == 4 and argv[3] != "--no-tags"):
        sys.exit(__doc__)
    folder, out = Path(argv[1]), Path(argv[2])
    with_tags = len(argv) == 3
    summary = dict(line.split() for line in
                   (folder / "inputs.txt").read_text().splitlines() if line)
    rows, width, images = int(summary["rows"]), int(summary["width"]), int(summary["images"])
    if width != WIDTH or images != 0:
        sys.exit(f"the dump has width {width} and {images} pictures; "
                 f"text-only {WIDTH}-wide rows are needed")
    values = (folder / "rows.bf16").read_bytes()
    tags = (folder / "tags.u8").read_bytes()
    if len(values) != rows * WIDTH * 2 or len(tags) != rows:
        sys.exit("rows.bf16 / tags.u8 do not match inputs.txt")
    if any(t != 1 for t in tags):
        sys.exit("the dump has picture rows (tag 0): format 1 is text only")
    header = {"__metadata__": METADATA,
              "embedding": {"dtype": "BF16", "shape": [rows, WIDTH],
                            "data_offsets": [0, len(values)]}}
    if with_tags:
        header["tags"] = {"dtype": "U8", "shape": [rows],
                          "data_offsets": [len(values), len(values) + rows]}
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    data = values + (tags if with_tags else b"")
    out.write_bytes(struct.pack("<Q", len(text)) + text + data)
    print(f"{out}: {rows} rows, {len(text) + 8 + len(data)} bytes")


if __name__ == "__main__":
    main(sys.argv)
