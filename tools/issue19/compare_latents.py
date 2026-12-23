#!/usr/bin/env python3
"""Compare two clip latent files (H3LT v1, h3_params.save_latent_path):
the header, the F32 video latent [24,T,H,W] and the normalized audio latent
[32,2,T], each byte for byte, and the largest difference where they differ.

  compare_latents.py <a.h3lt> <b.h3lt>

Exit 0 when the video and the audio both match. Standard library only.
"""
import struct
import sys
from array import array

MAGIC = 0x544C3348  # "H3LT"


def read(path):
    data = open(path, "rb").read()
    header = struct.unpack_from("<9i", data, 0)
    magic, version, vc, lt, lh, lw, ac, at, frames = header
    if magic & 0xFFFFFFFF != MAGIC or version != 1:
        sys.exit(f"{path}: not an H3LT v1 file")
    video_bytes = 4 * vc * lt * lh * lw
    audio_bytes = 4 * ac * 2 * at
    start = 36
    if len(data) != start + video_bytes + audio_bytes:
        sys.exit(f"{path}: {len(data)} bytes, the header says "
                 f"{start + video_bytes + audio_bytes}")
    video = data[start:start + video_bytes]
    audio = data[start + video_bytes:]
    return header, video, audio


def largest_difference(a, b):
    x, y = array("f"), array("f")
    x.frombytes(a)
    y.frombytes(b)
    worst, count = 0.0, 0
    for p, q in zip(x, y):
        if p != q:
            count += 1
            worst = max(worst, abs(p - q))
    return worst, count, len(x)


def main(argv):
    if len(argv) != 3:
        sys.exit(__doc__)
    (ha, va, aa), (hb, vb, ab) = read(argv[1]), read(argv[2])
    ok = True
    print("header", "same" if ha == hb else f"DIFFERENT {ha} vs {hb}",
          "(video %dx%dx%dx%d, audio %dx2x%d, %d frames)" % (ha[2], ha[3], ha[4], ha[5], ha[6], ha[7], ha[8]))
    ok &= ha == hb
    for name, x, y in (("video", va, vb), ("audio", aa, ab)):
        if x == y:
            print(f"{name} latent: byte-identical ({len(x)} bytes)")
            continue
        ok = False
        if len(x) != len(y):
            print(f"{name} latent: DIFFERENT sizes {len(x)} vs {len(y)}")
            continue
        worst, count, total = largest_difference(x, y)
        print(f"{name} latent: DIFFERENT in {count} of {total} values, "
              f"largest |difference| {worst:.6g}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(sys.argv)
