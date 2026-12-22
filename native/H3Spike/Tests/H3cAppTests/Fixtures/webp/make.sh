#!/bin/sh
# Makes the WebP files the upload tests read (UploadWebPTests,
# UploadNormalizerTests) with libwebp's tools (1.6.0: cwebp, webpmux,
# img2webp) from the teapot photo in docs/assets/image.
set -eu
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
swift sources.swift ../../../../../../docs/assets/image/teapot.jpg "$work"
p3="/System/Library/ColorSync/Profiles/Display P3.icc"
cwebp -quiet -q 85 "$work/photo.png" -o lossy.webp                                      # VP8
cwebp -quiet -lossless "$work/photo.png" -o lossless.webp                               # VP8L
cwebp -quiet -q 85 -alpha_q 90 "$work/photo-alpha.png" -o lossy-alpha.webp              # VP8X ALPH VP8
cwebp -quiet -q 85 -alpha_method 0 "$work/pattern-alpha.png" -o lossy-alpha-raw.webp    # raw ALPH
cwebp -quiet -lossless "$work/photo-alpha.png" -o lossless-alpha.webp                   # VP8L, alpha
cwebp -quiet -lossless -exact "$work/pattern-alpha.png" -o lossless-alpha-exact.webp    # colour under alpha 0
cwebp -quiet -q 85 "$work/small.png" -o "$work/small.webp"
cwebp -quiet -lossless "$work/small.png" -o "$work/small-lossless.webp"
webpmux -set exif "$work/exif6.bin" "$work/small.webp" -o exif6.webp >/dev/null          # VP8X VP8 EXIF
webpmux -set exif "$work/exif8.bin" "$work/small-lossless.webp" -o exif8-lossless.webp >/dev/null
webpmux -set icc "$p3" lossy.webp -o p3.webp >/dev/null                                 # VP8X ICCP VP8
webpmux -set icc "$p3" lossy-alpha.webp -o p3-alpha.webp >/dev/null                     # VP8X ICCP ALPH VP8
sips -s format png -c 96 160 "$work/small.png" --out "$work/frame2.png" >/dev/null
sips -s format png -c 96 160 "$work/photo.png" --out "$work/frame1.png" >/dev/null
img2webp -lossy "$work/frame1.png" "$work/frame2.png" -o animated.webp 2>/dev/null      # ANIM ANMF ANMF
