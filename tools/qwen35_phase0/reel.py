#!/usr/bin/env python3
"""Q0: one video to watch with sound - the named clips of one or more cases
in a row, each after a title card that says which it is.

  reel.py <out.mp4> <case>/<name>=<label> ...

<case>/<name> is $Q0_OUT/<case>/<name>.mp4. Needs Pillow and ffmpeg.
"""
import glob
import os
import subprocess
import sys
import tempfile
import unicodedata

from PIL import Image, ImageDraw, ImageFont

OUT = os.environ.get("Q0_OUT", os.path.expanduser("~/H3cApp-models/qwen35/q0"))


def font(size):
    for path in glob.glob("/System/Library/Fonts/*.ttc"):
        if "ヒラギノ角ゴシック W4" in unicodedata.normalize("NFC", path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def main():
    target, items = sys.argv[1], sys.argv[2:]
    work = tempfile.mkdtemp()
    inputs, graph = [], []
    for index, item in enumerate(items):
        clip, label = item.split("=", 1)
        video = os.path.join(OUT, clip + ".mp4")
        size = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height", "-of", "csv=p=0", video],
            capture_output=True, text=True, check=True).stdout.strip().split(",")
        width, height = int(size[0]), int(size[1])
        card = Image.new("RGB", (width, height), (16, 16, 16))
        draw = ImageDraw.Draw(card)
        lines = label.split("|")
        for row, line in enumerate(lines):
            draw.text((width // 2, height // 2 + (row - (len(lines) - 1) / 2) * 46), line,
                      font=font(30), fill=(240, 240, 240), anchor="mm")
        picture = os.path.join(work, "card%d.png" % index)
        card.save(picture)
        inputs += ["-loop", "1", "-t", "1.5", "-r", "24", "-i", picture,
                   "-f", "lavfi", "-t", "1.5", "-i", "anullsrc=r=32000:cl=stereo",
                   "-i", video]
        base = index * 3
        graph.append("[%d:v]format=yuv420p,setsar=1[c%d]" % (base, index))
        graph.append("[%d:v]format=yuv420p,setsar=1[v%d]" % (base + 2, index))
    order = "".join("[c%d][%d:a][v%d][%d:a]" % (i, i * 3 + 1, i, i * 3 + 2)
                    for i in range(len(items)))
    graph.append("%sconcat=n=%d:v=1:a=1[v][a]" % (order, len(items) * 2))
    subprocess.run(["ffmpeg", "-y", "-v", "error"] + inputs +
                   ["-filter_complex", ";".join(graph), "-map", "[v]", "-map", "[a]",
                    "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", target], check=True)
    print("wrote", target)


if __name__ == "__main__":
    main()
