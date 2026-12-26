#!/bin/sh
# Memory while ComfyUI and H3cApp run together (Issue #19), every 2 s to a CSV
# until Ctrl-C:  watch_memory.sh out.csv
# Columns: time, free % (memory_pressure), swap used MiB, compressed pages,
# H3cApp RSS MiB, ComfyUI (python main.py) RSS MiB.
set -u
out=${1:?usage: watch_memory.sh out.csv}
echo "time,free_percent,swap_used_mib,compressed_pages,h3capp_rss_mib,comfyui_rss_mib" > "$out"
while :; do
  free=$(memory_pressure 2>/dev/null | sed -n 's/.*free percentage: \([0-9]*\)%.*/\1/p')
  swap=$(sysctl -n vm.swapusage | sed -n 's/.*used = \([0-9.]*\)M.*/\1/p')
  comp=$(vm_stat | sed -n 's/Pages occupied by compressor: *\([0-9]*\)\./\1/p')
  rss() { pids=$(pgrep -f "$1" | tr '\n' ',' | sed 's/,$//'); [ -n "$pids" ] && ps -o rss= -p "$pids" | awk '{s+=$1} END {printf "%.0f", s/1024}' || echo 0; }
  echo "$(date +%H:%M:%S),$free,$swap,$comp,$(rss 'MacOS/H3cApp'),$(rss 'main.py')" >> "$out"
  sleep 2
done
