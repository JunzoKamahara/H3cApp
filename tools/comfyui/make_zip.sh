#!/bin/sh
# The ComfyUI node's ZIP: only the ComfyUI-H3cApp-Jobs folder, no caches.
#   tools/comfyui/make_zip.sh [output directory, default build/comfyui]
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${1:-"$root/build/comfyui"}
version=$(sed -n 's/^version = "\(.*\)"/\1/p' "$here/ComfyUI-H3cApp-Jobs/pyproject.toml")
mkdir -p "$out"
zip_path="$out/ComfyUI-H3cApp-Jobs-$version.zip"
rm -f "$zip_path"
cd "$here"
zip -q -r -X "$zip_path" ComfyUI-H3cApp-Jobs -x '*/__pycache__/*' '*.pyc' '*/.DS_Store'
echo "$zip_path"
