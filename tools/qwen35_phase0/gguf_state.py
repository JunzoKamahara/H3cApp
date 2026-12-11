#!/usr/bin/env python3
"""Q0 of docs/plans/QWEN35_ENCODER_PLAN.ja.md: a GGUF of Qwen3.5-9B (and the
GGUF of its vision tower) as a state dict under the names of the BF16
release, for encode.py --weights, so the same reference computes the rows
from the quantized weights.

  gguf_state.py list <file.gguf>
  gguf_state.py state --base <Qwen3.5-9B dir> --quant <libh3quant.dylib>
        [--layers 20] [--vision <mmproj.gguf>] --out <state.safetensors>
        [--report <file.json>] <model.gguf>

The values are expanded by the engine's own dequantizer (src/io/h3_quant.c,
built alone: cc -O2 -shared -o libh3quant.dylib src/io/h3_quant.c). No name
table is taken on trust: each GGUF tensor is paired with the tensor of the
BF16 release (same layer, same count of values) that it is closest to, under
the changes llama.cpp's converter is seen to make, and the pairing has to be
the same in every layer. The report says how far each quantized tensor is
from the BF16 one. The changes found in unsloth/Qwen3.5-9B-GGUF:
  - the norms' weights are stored + 1 (not the Gated DeltaNet's own norm);
  - A_log is stored as -exp(A_log);
  - conv1d's middle axis is dropped;
  - the Gated DeltaNet's value heads are in another order. The release
    keeps the two value heads of a key head side by side (head 2k + r); the
    GGUF keeps them a round apart (head r * 16 + k). It touches A_log,
    dt_bias, the rows of in_proj_a, in_proj_b and in_proj_z, the value rows
    of in_proj_qkv and of conv1d, and the columns of out_proj;
  - the vision tower's patch embedding is two tensors, one per frame.
"""
import argparse
import ctypes
import glob
import json
import mmap
import os
import re
import shutil
import struct
import sys

import numpy as np

GGML_NAMES = {0: "F32", 1: "F16", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 30: "BF16"}
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class Gguf:
    """The header of a GGUF file (v2/v3, little-endian) and its tensor bytes."""

    def __init__(self, path):
        self.path = path
        self.file = open(path, "rb")
        self.map = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        self.at = 0
        magic, version, tensors, pairs = self.take("<4sIQQ")
        assert magic == b"GGUF" and version in (2, 3), (magic, version)
        self.meta = {}
        for _ in range(pairs):
            key = self.string()
            self.meta[key] = self.value(self.take("<I")[0])
        self.tensors = {}
        for _ in range(tensors):
            name = self.string()
            dims = self.take("<%dQ" % self.take("<I")[0])
            kind, offset = self.take("<IQ")
            self.tensors[name] = {"shape": tuple(reversed(dims)), "type": kind, "offset": offset}
        align = int(self.meta.get("general.alignment", 32))
        self.data = (self.at + align - 1) // align * align

    def take(self, fmt):
        values = struct.unpack_from(fmt, self.map, self.at)
        self.at += struct.calcsize(fmt)
        return values

    def string(self):
        length = self.take("<Q")[0]
        value = self.map[self.at:self.at + length]
        self.at += length
        return value.decode("utf-8", "replace")

    def value(self, kind):
        if kind == 8:
            return self.string()
        if kind == 9:
            inner, count = self.take("<IQ")
            if inner in SCALARS:
                values = self.take("<%d%s" % (count, SCALARS[inner]))
                return list(values) if count <= 64 else "<%d values>" % count
            values = [self.value(inner) for _ in range(count)]
            return values if count <= 64 else "<%d values>" % count
        return self.take("<" + SCALARS[kind])[0]

    def raw(self, name, count_bytes):
        start = self.data + self.tensors[name]["offset"]
        return np.frombuffer(self.map, dtype=np.uint8, count=count_bytes, offset=start)


class Quant:
    def __init__(self, library):
        self.lib = ctypes.CDLL(library)
        self.lib.h3_quant_from_ggml.restype = ctypes.c_int
        self.lib.h3_quant_from_ggml.argtypes = [ctypes.c_uint32]
        self.lib.h3_quant_bytes.restype = ctypes.c_uint64
        self.lib.h3_quant_bytes.argtypes = [ctypes.c_int, ctypes.c_uint64]
        self.lib.h3_quant_dequantize.restype = ctypes.c_int
        self.lib.h3_quant_dequantize.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]

    def values(self, gguf, name):
        """The tensor as F32, in its numpy shape."""
        info = gguf.tensors[name]
        count = int(np.prod(info["shape"])) if info["shape"] else 1
        kind = self.lib.h3_quant_from_ggml(info["type"])
        assert kind != 0, (name, info["type"])
        size = self.lib.h3_quant_bytes(kind, count)
        assert size, (name, info)
        source = gguf.raw(name, size)
        out = np.empty(count, dtype=np.float32)
        ok = self.lib.h3_quant_dequantize(kind, source.ctypes.data, count, out.ctypes.data)
        assert ok, name
        return out.reshape(info["shape"])


class Release:
    """The BF16 release's tensors, read one at a time."""

    def __init__(self, base):
        from safetensors import safe_open
        self.files = [safe_open(path, "pt") for path in
                      sorted(glob.glob(os.path.join(base, "model.safetensors-*.safetensors")))]
        self.where = {name: f for f in self.files for name in f.keys()}
        self.shapes = {name: tuple(f.get_slice(name).get_shape()) for name, f in self.where.items()}

    def values(self, name):
        return self.where[name].get_tensor(name).float().numpy()


class Writer:
    """A safetensors file of BF16 tensors, written one tensor at a time."""

    def __init__(self, path):
        self.path, self.header, self.size = path, {}, 0
        self.data = open(path + ".data", "wb")

    def __contains__(self, name):
        return name in self.header

    def add(self, name, values, shape):
        import torch
        assert name not in self.header, name
        half = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32)).to(torch.bfloat16)
        raw = half.view(torch.int16).numpy().tobytes()
        assert len(raw) == 2 * int(np.prod(shape)), (name, shape)
        self.data.write(raw)
        self.header[name] = {"dtype": "BF16", "shape": list(shape),
                             "data_offsets": [self.size, self.size + len(raw)]}
        self.size += len(raw)

    def close(self, metadata):
        self.data.close()
        header = dict(self.header)
        header["__metadata__"] = metadata
        text = json.dumps(header, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 8)
        with open(self.path, "wb") as out, open(self.path + ".data", "rb") as data:
            out.write(struct.pack("<Q", len(text)))
            out.write(text)
            shutil.copyfileobj(data, out, 64 << 20)
        os.remove(self.path + ".data")


def distance(a, b):
    """|a - b| / |b|, on a sample when the tensors are large."""
    a, b = a.reshape(-1), b.reshape(-1)
    if a.size > 4_000_000:
        step = a.size // 2_000_000
        a, b = a[::step], b[::step]
    a, b = a.astype(np.float64), b.astype(np.float64)
    norm = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / norm) if norm > 0 else float(np.abs(a).max())


# GGUF value g to the release's value, tried in this order.
CHANGES = [
    ("same", lambda g: g),
    ("minus 1", lambda g: g - 1.0),
    ("log of minus", lambda g: np.log(-g) if (g < 0).all() else None),
    ("log", lambda g: np.log(g) if (g > 0).all() else None),
]


def regroup(g, axis, keys, start=0):
    """Value heads from the GGUF's order (r * keys + k) to the release's
    (k * rounds + r) along `axis`, from index `start` on."""
    g = np.moveaxis(g, axis, 0)
    part = g[start:]
    heads = 2 * keys            # two value heads per key head in Qwen3.5
    if part.shape[0] == 0 or part.shape[0] % heads:
        return None
    width = part.shape[0] // heads
    part = part.reshape((2, keys, width) + part.shape[1:]).swapaxes(0, 1).reshape(part.shape)
    return np.moveaxis(np.concatenate([g[:start], part]), 0, axis)


def orders(keys):
    """The orders of the value heads tried: (label, function of g shaped
    as the release's tensor)."""
    return [
        ("as is", lambda g: g),
        ("heads on axis 0", lambda g: regroup(g, 0, keys)),
        ("heads on axis 1", lambda g: regroup(g, 1, keys) if g.ndim > 1 else None),
        ("heads on the last half of axis 0",
         lambda g: regroup(g, 0, keys, g.shape[0] // 2) if g.shape[0] % 2 == 0 else None),
    ]


def pair(g, candidates, release, keys):
    """The release tensor closest to g: (distance, name, change, order,
    the values as the release has them)."""
    best = None
    for name in candidates:
        if int(np.prod(release.shapes[name])) != g.size:
            continue
        theirs = release.values(name)
        shaped = g.reshape(theirs.shape)
        for order, arrange in orders(keys):
            arranged = arrange(shaped)
            if arranged is None:
                continue
            for label, change in CHANGES if g.size < 1_000_000 else CHANGES[:1]:
                ours = change(arranged)
                if ours is None or not np.isfinite(ours).all():
                    continue
                d = distance(ours, theirs)
                if best is None or d < best[0] - 1e-9:
                    best = (d, name, label, order, ours)
    return best


def command_list(path):
    gguf = Gguf(path)
    for key, value in gguf.meta.items():
        text = repr(value)
        print("%s = %s" % (key, text if len(text) < 200 else text[:200] + "..."))
    kinds = {}
    for name, info in gguf.tensors.items():
        kind = GGML_NAMES.get(info["type"], str(info["type"]))
        kinds[kind] = kinds.get(kind, 0) + 1
        print("%-48s %-5s %s" % (name, kind, list(info["shape"])))
    print(len(gguf.tensors), "tensors", kinds)


def language(args, quant, release, state, report):
    gguf = Gguf(args.model)
    prefix = "model.language_model."
    arch = gguf.meta["general.architecture"]
    keys = int(gguf.meta[arch + ".ssm.group_count"])
    assert int(gguf.meta[arch + ".ssm.inner_size"]) // int(gguf.meta[arch + ".ssm.state_size"]) \
        == 2 * keys, "not two value heads per key head"
    report["key_heads"] = keys
    table = {}       # GGUF suffix -> (release suffix, change), the same in every layer
    for name in gguf.tensors:
        match = re.match(r"blk\.(\d+)\.(.+)$", name)
        if match:
            layer, suffix = int(match.group(1)), match.group(2)
            if layer >= args.layers:
                continue
            scope = "%slayers.%d." % (prefix, layer)
            candidates = [n for n in release.shapes if n.startswith(scope)]
        elif name == "token_embd.weight":
            suffix, scope = name, prefix
            candidates = [prefix + "embed_tokens.weight"]
        else:
            continue   # output.weight, output_norm.weight: not used below the tap
        g = quant.values(gguf, name)
        d, theirs, change, order, values = pair(g, candidates, release, keys)
        kind = GGML_NAMES[gguf.tensors[name]["type"]]
        limit = 1e-3 if kind in ("F32", "F16", "BF16") else 0.15
        assert d < limit, (name, theirs, change, order, d)
        found = (theirs[len(scope):], change, order)
        known = table.setdefault(suffix, found)
        assert known == found, (name, known, found)
        assert theirs not in state, (name, theirs)
        state.add(theirs, values, release.shapes[theirs])
        report["tensors"].append({"gguf": name, "name": theirs, "type": kind, "change": change,
                                  "order": order, "distance": round(d, 6)})
        print("%-30s %-5s -> %-58s %-12s %-32s %.5f" % (
            name, kind, theirs[len(prefix):], change, order, d), flush=True)
    report["language_names"] = {k: list(v) for k, v in sorted(table.items())}
    wanted = [n for n in release.shapes if n.startswith(prefix + "layers.")
              and int(n[len(prefix + "layers."):].split(".")[0]) < args.layers]
    missing = [n for n in wanted + [prefix + "embed_tokens.weight"] if n not in state]
    assert not missing, missing


def vision(args, quant, release, state, report):
    """The vision tower's GGUF holds the release's values unquantized, so
    every tensor has to pair exactly. The two halves of the patch embedding
    (one per frame of the pair) are joined back."""
    gguf = Gguf(args.vision)
    prefix = "model.visual."
    table = {}
    outside = [n for n in release.shapes if n.startswith(prefix)
               and not n.startswith(prefix + "blocks.")]
    for name in gguf.tensors:
        if name == "v.patch_embd.weight.1":
            continue
        g = quant.values(gguf, name)
        match = re.match(r"v\.blk\.(\d+)\.(.+)$", name)
        if match:
            suffix, scope = match.group(2), "%sblocks.%d." % (prefix, int(match.group(1)))
            candidates = [n for n in release.shapes if n.startswith(scope)]
        else:
            suffix, scope, candidates = name, prefix, outside
            if name == "v.patch_embd.weight":
                g = np.stack([g, quant.values(gguf, name + ".1")], axis=2)
        d, theirs, change, order, g = pair(g, candidates, release, 16)
        assert d < 1e-6 and change == "same" and order == "as is", (name, theirs, change, order, d)
        known = table.setdefault(suffix, theirs[len(scope):])
        assert known == theirs[len(scope):], (name, known, theirs)
        state.add(theirs, g, release.shapes[theirs])
        report["tensors"].append({"gguf": name, "name": theirs, "change": change,
                                  "type": GGML_NAMES[gguf.tensors[name]["type"]],
                                  "distance": round(d, 9)})
    report["vision_names"] = dict(sorted(table.items()))
    for key, value in sorted(table.items()):
        print("%-28s -> %s" % (key, value))
    missing = [n for n in release.shapes if n.startswith(prefix) and n not in state]
    assert not missing, missing
    print("vision tower: %d tensors, all equal to the release's" % len(
        [n for n in state.header if n.startswith(prefix)]))


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "list":
        return command_list(sys.argv[2])
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["state"])
    parser.add_argument("--base", required=True)
    parser.add_argument("--quant", required=True)
    parser.add_argument("--layers", type=int, default=20)
    parser.add_argument("--vision")
    parser.add_argument("--out", required=True)
    parser.add_argument("--report")
    parser.add_argument("model")
    args = parser.parse_args()
    quant, release = Quant(args.quant), Release(args.base)
    state = Writer(args.out)
    report = {"model": args.model, "vision": args.vision, "tensors": []}
    language(args, quant, release, state, report)
    if args.vision:
        vision(args, quant, release, state, report)
    state.close({"source": os.path.basename(args.model),
                 "vision": os.path.basename(args.vision) if args.vision else "",
                 "layers": str(args.layers)})
    if args.report:
        json.dump(report, open(args.report, "w"), indent=1)
    print("wrote", args.out, len(state.header), "tensors")


if __name__ == "__main__":
    main()
