#!/usr/bin/env python3
"""Copy the time_embedder.* tensors of a full H3 checkpoint into a small file.

  python3 extract_time_embedder.py <full checkpoint.safetensors> <output.safetensors>

Only the header and those tensors are read, so a 34 GB file takes seconds.
Tensor names, dtypes and any name prefix are kept as they are.
For a checkpoint split into several files, give the one that holds them.
Python 3 standard library only.
"""
import json, struct, sys

def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__.strip())
    src, dst = sys.argv[1], sys.argv[2]
    with open(src, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        names = sorted(k for k in header if k != "__metadata__" and
                       (k.startswith("time_embedder.") or ".time_embedder." in k))
        if not names:
            sys.exit("no time_embedder tensors in " + src +
                     " (a pruned checkpoint has none: use the full one)")
        out, blobs, pos = {}, [], 0
        for k in names:
            t = header[k]
            a, b = t["data_offsets"]
            f.seek(base + a)
            data = f.read(b - a)
            if len(data) != b - a:
                sys.exit("file ends early: " + src)
            out[k] = {"dtype": t["dtype"], "shape": t["shape"],
                      "data_offsets": [pos, pos + len(data)]}
            blobs.append(data)
            pos += len(data)
    out["__metadata__"] = {"source": src.rsplit("/", 1)[-1] + " (time_embedder only)"}
    h = json.dumps(out, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(dst, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for data in blobs:
            f.write(data)
    for k in names:
        print(k, out[k]["dtype"], out[k]["shape"])
    print("wrote", dst, 8 + len(h) + pos, "bytes")

if __name__ == "__main__":
    main()
