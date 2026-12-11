#!/bin/zsh
# docs/plans/QWEN35_ENCODER_PLAN.ja.md, A.9: a matrix fitted on the Mac Studio,
# from its file to clips to listen to. Rows from PyTorch (apply.py; works
# with <d> lines too), then the generations (run.py gen), the frame sheets
# and one reel with sound per dialogue case, beside the 32B and 9B+LoRA.
#
#   keys_gen.sh <key.safetensors> <tag> <Qwen3-VL folder> [cases...]
#
# Default cases: d1 d2 d2k e3 j1 (about an hour at 20 steps). Nothing else
# on the GPU meanwhile. Clips already made are skipped.
set -e
HERE=${0:A:h}
KEY=$1 TAG=$2 MODEL=$3; shift 3
CASES=(${@:-d1 d2 d2k e3 j1})
: ${PY:=$HOME/H3cApp-models/ph3-venv/bin/python}
: ${ROWS:=$HOME/H3cApp-models/qwen35/fit/q0_rows32}
: ${Q0_OUT:=$HOME/H3cApp-models/qwen35/q0}
$PY $HERE/apply.py --model $MODEL --key $KEY --tag $TAG --rows $ROWS $CASES
for case in $CASES; do $PY $HERE/run.py gen $TAG $case; done
mkdir -p $Q0_OUT/sheets $Q0_OUT/review
typeset -A LINE
LINE=(d1 "英語の台詞「Good morning! Your coffee is ready.」" d2 "日本語の台詞（漢字）「熱いから気をつけてね」"
      d2k "日本語の台詞（かな）「あついからきをつけてね」" e3 "英語の描写（陶芸の工房）" j1 "日本語の文（赤い傘の女性を後ろから）")
for case in $CASES; do
  $PY $HERE/sheet.py $Q0_OUT/$case $Q0_OUT/sheets/${case}_$TAG.png 32b v2 $TAG
  title=${LINE[$case]:-$case}
  $PY $HERE/reel.py $Q0_OUT/review/${TAG}_$case.mp4 "$case/32b=$title|① 32B（いまの方式）" \
      "$case/v2=$title|② 9B＋投影＋LoRA" "$case/$TAG=$title|③ $TAG（自分で求めた行列）"
done
echo "sheets: $Q0_OUT/sheets/*_$TAG.png  reels: $Q0_OUT/review/${TAG}_*.mp4"
