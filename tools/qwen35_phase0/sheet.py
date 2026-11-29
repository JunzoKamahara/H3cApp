#!/usr/bin/env python3
"""Q0: the variants of one case side by side, for a first look before the
clips are watched with sound. One row per variant, six evenly spaced frames
in each row, the variant's name under its first frame.

    sheet.py <case dir> <out.png> <variant> [variant ...]

where <case dir>/<variant>.mp4 is a clip run.py wrote. Needs ffmpeg and
Pillow. Also prints each clip's mean audio volume (ffmpeg's volumedetect).
"""
import io
import re
import subprocess
import sys

from PIL import Image, ImageDraw

COLUMNS = 6
CELL = 336


def frame_count(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                          "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", path],
                         capture_output=True, text=True).stdout
    return int(out.strip().split(",")[0])


def frame(path, index):
    data = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf",
                           "select=eq(n\\,%d),scale=%d:-2" % (index, CELL), "-frames:v", "1",
                           "-f", "image2pipe", "-vcodec", "png", "-"],
                          capture_output=True).stdout
    return Image.open(io.BytesIO(data)).convert("RGB")


def volume(path):
    log = subprocess.run(["ffmpeg", "-hide_banner", "-i", path, "-af", "volumedetect", "-vn",
                          "-f", "null", "-"], capture_output=True, text=True).stderr
    found = re.search(r"mean_volume: (-?[\d.]+) dB", log)
    return float(found.group(1)) if found else None


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    directory, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    rows = []
    for name in names:
        path = "%s/%s.mp4" % (directory, name)
        count = frame_count(path)
        picks = [round(i * (count - 1) / (COLUMNS - 1)) for i in range(COLUMNS)]
        rows.append((name, [frame(path, index) for index in picks]))
        print("%s: %d frames, mean volume %s dB" % (name, count, volume(path)))
    height = rows[0][1][0].height
    label = 18
    sheet = Image.new("RGB", (CELL * COLUMNS, (height + label) * len(rows)), "white")
    draw = ImageDraw.Draw(sheet)
    for row, (name, cells) in enumerate(rows):
        top = row * (height + label)
        for column, cell in enumerate(cells):
            sheet.paste(cell, (column * CELL, top))
        draw.text((4, top + height + 2), name, fill="black")
    sheet.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
