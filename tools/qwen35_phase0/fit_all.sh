#!/bin/zsh
# docs/plans/QWEN35_ENCODER_PLAN.ja.md, A.9: every step of fitting an own matrix
# from a small Qwen3-VL to H3's text rows, in order. Set the five paths
# below (or pass them in the environment), then run one step at a time:
#
#   fit_all.sh prompts | rows32 | collect | sweep | all
#   fit_all.sh one <features> <layers> [fit.py options]     one more fit
#
# prompts  the prompt files (corpus.py; the same files on every machine)
# rows32   the 32B's rows for them (the engine; GPU; skips what is done)
# collect  the small models' hidden states (PyTorch; GPU)
# sweep    the fits, reports only (CPU): one layer at a time, then several
#          layers, then without the scaling, then half the prompts
# A key is written by running fit.py with --out for the fit one wants.
set -e
HERE=${0:A:h}
ROOT=${HERE:h:h}                                   # the engine's checkout
: ${FIT:=$HOME/H3cApp-models/qwen35/fit}           # everything this writes
: ${H3:="$HOME/Library/Application Support/H3cApp/Imported/MiniMax-H3 GGUF/Ref2VA"}   # text_encoder/, tokenizer/
: ${VL2B:=$HOME/H3cApp-models/qwen35/Qwen3-VL-2B}
: ${VL4B:=$HOME/H3cApp-models/qwen35/Qwen3-VL-4B}
: ${PY:=python3}
: ${COUNT:=480}
LAYERS_2B=0,8,12,16,20,24,26,27,28
LAYERS_4B=0,8,16,20,24,28,32,35,36

prompts() { $PY $HERE/corpus.py $FIT/prompts $COUNT }

rows32() {
  (cd $ROOT/build/bin && ./h3_text_rows_batch "$H3/tokenizer/tokenizer.json" "$H3/text_encoder" \
      $FIT/prompts $FIT/rows32 h3_shaders.metal)
}

collect() {
  for tags in keep quotes; do
    $PY $HERE/collect.py --model $VL2B --rows $FIT/rows32 --out $FIT/x_2b_$tags --tags $tags --layers $LAYERS_2B
    $PY $HERE/collect.py --model $VL4B --rows $FIT/rows32 --out $FIT/x_4b_$tags --tags $tags --layers $LAYERS_4B
  done
}

one() {   # one <features> <layers> [more options]: a fit, its report under reports/
  local features=$1 layers=$2; shift 2
  local name=${features}_L${layers//,/-} option
  for option in "$@"; do name+=_${option#--}; done
  mkdir -p $FIT/reports
  echo "== $name"
  $PY $HERE/fit.py --features $FIT/$features --index $FIT/prompts/index.json --layers $layers \
      --report $FIT/reports/$name.json "$@" | tee $FIT/reports/$name.txt
}

sweep() {
  for layer in ${(s:,:)LAYERS_2B}; do one x_2b_keep $layer; done
  for layer in ${(s:,:)LAYERS_4B}; do one x_4b_keep $layer; done
  for layers in 16,28 0,28 0,16,28 0,12,20,28 0,8,16,24,28; do one x_2b_keep $layers; done
  for layers in 20,36 0,36 0,20,36 0,16,24,36 0,8,16,24,36; do one x_4b_keep $layers; done
  one x_2b_quotes 28
  one x_4b_quotes 36
  one x_2b_keep 28 --plain
  one x_4b_keep 36 --plain
  one x_2b_keep 28 --part 0.5
  one x_2b_keep 0,12,20,28 --part 0.5
}

case $1 in
  prompts|rows32|collect|sweep) $1 ;;
  one) shift; one "$@" ;;
  all) prompts; rows32; collect; sweep ;;
  *) sed -n 2,15p $0 ;;
esac
