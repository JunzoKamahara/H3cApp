# Q0: Qwen3.5-9B as H3's text and image encoder, before the engine has one

The first step of `docs/plans/QWEN35_ENCODER_PLAN.ja.md`: is a video made from
the rows of Qwen3.5-9B + the H3 LoRA + the H3 projection
(`Alissonerdx/Qwen3.5-9B-Minimax-H3`) good enough to build the encoder into
the engine? The rows are computed with PyTorch here and handed to the
engine as a file.

## What the engine got for this

Two diagnostics, off unless set (`src/core/h3_text_rows.c`):

| Setting | What it does |
|---|---|
| `H3_TEXT_INPUT_DUMP=<dir>` | Writes what the text encoder is given (`prompt.txt`; per picture `image_<n>.f32`, F32 [3, H, W] in [0,1], and `image_<n>.txt`, "H W") and the rows it gives (`rows.bf16`, `tags.u8`, `inputs.txt`). |
| `H3_TEXT_ROWS_FILE=<file>` | Takes the text rows from a safetensors (`embedding` BF16 [rows, 5120], optional `tags` U8 [rows]) in place of the text encoder and of Qwen's vision tower. |

Both take image references only (no reference video). Feeding the 32B's own
rows back (`rows_from_dump.py`) gives the same frames byte for byte, with
and without references.

`h3_generate_cli` also takes `H3SPIKE_LAST_FRAME` and
`H3SPIKE_REF_IMAGES=<file>;<file>;...`.

## Files

| File | |
|---|---|
| `cases.json` | The 13 cases: English, Japanese, dialogue tags, first/last frame, 1 to 4 reference images; `d2k` (d2 with its spoken line in kana), `r2g` (r2 with the two people named by picture number only), `r2sw` and `r2un` (dumps only: r2's rows from other pictures); and the few-step samplers. |
| `run.py` | `dump`, `gen <variant>`, `few <sampler> <variant>`: the generations through `build/bin/h3_generate_cli`. |
| `encode.py` | The rows from Qwen3.5 for each dump (PyTorch), and how they compare with the 32B's. Two methods: `--projection` (+ `--lora`), the 9B's first 20 layers; `--key`, every layer and the final norm of an unchanged Qwen3.5 of any size and one fitted matrix (`Alissonerdx/TE-PK-Minimax-H3`). |
| `rows_from_dump.py` | The check of `H3_TEXT_ROWS_FILE` above. |
| `gguf_state.py` | A GGUF of the 9B (and the GGUF of its vision tower) as a state dict under the BF16 release's names, for `encode.py --weights`: the rows from the quantized weights. Pairs every tensor with the release's by value, so it also says what the GGUF changes (names, norm weights + 1, -exp(A_log), the order of the value heads). |
| `sheet.py` | Six frames of each variant of a case, one row per variant, and each one's mean volume. |
| `reel.py` | Named clips in a row behind title cards: one video to watch with sound. |
| `corpus.py` | Prompts to fit a small text encoder on, written from word lists with a fixed seed (three-part descriptions with and without `<d>` lines in English and Japanese, kanji and kana; plain English; plain Japanese). The cases above are added as `q0_<id>`, never fitted on. |
| `collect.py` | The hidden states of a small Qwen3-VL (2B, 4B: the 32B's own tokenizer) at chosen layers for those prompts, under the engine's token IDs. `--tags quotes` feeds quotation marks where H3 has `<d>`, `</d>` (two unused, identical rows of a stock Qwen3-VL). |
| `fit.py` | Ridge regression in closed form from those hidden states (one layer, or several side by side) to the 32B's rows; lambda chosen on held-out prompts; closeness by kind of prompt and inside `<d>`. A one-layer result carries `tap` and is what the engine's `H3_TEXT_PROJECTION` reads. |
| `baseline.py` | The closeness of the Qwen3.5 rows to the 32B's, measured as `fit.py` measures (outside and inside `<d>`), on the rows both tokenizers cut the same way. |
| `keys_gen.sh` | A matrix brought back from the fitting: rows (`apply.py`), five generations, sheets and reels beside the 32B and 9B+LoRA. |
| `lang.py` | Seven fixed tasks for a small model as a prompt helper (Japanese to English, details kept, a Japanese line kept, JSON, kana, two pictures). |
| `kana.swift` | Option B of plan §4.4: the kanji of a Japanese line opened into hiragana with the OS's own analysis; `--check` against expected kana. |
| `apply.py` | The rows of the picture-less cases from a small Qwen3-VL and a matrix of `fit.py`, as `rows_<tag>.safetensors` for `run.py gen <tag>`. |
| `fit_all.sh` | Every step of the fitting in order (prompts, the 32B's rows, collection, the sweep), for a machine that does it alone. |
| `compare_rows.py` | Two folders of `h3_text_rows_batch` rows (two machines or builds): same token IDs, how close the rows are. |
| `fresh_compare.py` | Fitted matrices against 9B+projection+LoRA on fresh prompts that share no words with the fitting prompts. |
| `rows_bf16.py` | The 32B's rows from the unquantized BF16 release, one layer at a time (from a network share if need be): is Q4_K_M why a prompt is lost? |

`encode.py` is written from the published descriptions of the two methods.
The ComfyUI nodes (`alisson-anjos/ComfyUI-Qwen3.5-H3`,
`alisson-anjos/ComfyUI-H3-Text-Encoders`) are GPL-3.0; none of their code is
here.

## Steps

```sh
# weights: ~/H3cApp-models/qwen35/Qwen3.5-9B (Qwen/Qwen3.5-9B c2022362, BF16)
#          ~/H3cApp-models/qwen35/adapter   (Alissonerdx/Qwen3.5-9B-Minimax-H3 d47830a2)
make -j8 h3_generate_cli CCV_DIR=...
tools/qwen35_phase0/run.py dump                      # 13 x about 35 s
PY=~/H3cApp-models/ph3-venv/bin/python               # transformers 5.23, torch 2.15
Q=~/H3cApp-models/qwen35
$PY -I tools/qwen35_phase0/encode.py --base $Q/Qwen3.5-9B \
    --projection $Q/adapter/minimax_h3_qwen3.5_9b_projection_v2.safetensors \
    --lora $Q/adapter/minimax_h3_qwen3.5_9b_lora_v2.safetensors $Q/q0/*/   # tag v2
tools/qwen35_phase0/run.py gen 32b
tools/qwen35_phase0/run.py gen v2
tools/qwen35_phase0/run.py few pi_h3_4 v2 e3 d2 r2       # also hyperflow_6
Q0_SEED=101 tools/qwen35_phase0/run.py gen v2 j1        # another seed: v2_s101.mp4
$PY tools/qwen35_phase0/sheet.py $Q/q0/d2 $Q/q0/sheets/d2.png 32b v2

# the quantized 9B: $Q/gguf (unsloth/Qwen3.5-9B-GGUF 3885219b, Q4_K_M and mmproj-BF16)
cc -O2 -shared -o $Q/tools-build/libh3quant.dylib src/io/h3_quant.c
$PY -I tools/qwen35_phase0/gguf_state.py state --base $Q/Qwen3.5-9B \
    --quant $Q/tools-build/libh3quant.dylib --vision $Q/gguf/mmproj-BF16.gguf \
    --out $Q/state/q4km.safetensors --report $Q/state/q4km.json \
    $Q/gguf/Qwen3.5-9B-Q4_K_M.gguf                       # 11.6 GB, 3 minutes
$PY -I tools/qwen35_phase0/encode.py ... --weights $Q/state/q4km.safetensors \
    --tag v2_q4km $Q/q0/*/
tools/qwen35_phase0/run.py gen v2_q4km e3 d1 d2 r2

# the other method: $Q/pk (Alissonerdx/TE-PK-Minimax-H3 1356335f), $Q/Qwen3.5-2B (15852e8c)
$PY -I tools/qwen35_phase0/encode.py --base $Q/Qwen3.5-2B --tag pk2 \
    --key $Q/pk/qwen3.5/minimax_h3_32b_pk_ridge_qwen3.5_2b.safetensors $Q/q0/*/
$PY -I tools/qwen35_phase0/encode.py --base $Q/Qwen3.5-9B --tag pk9 --stream \
    --key $Q/pk/qwen3.5/minimax_h3_32b_pk_ridge_qwen3.5_9b.safetensors $Q/q0/*/   # a minute a case
tools/qwen35_phase0/run.py gen pk2 d2

# what the picture rows do: the 32B's rows with another picture's rows, the references unchanged
tools/qwen35_phase0/run.py dump r2sw && $PY -I tools/qwen35_phase0/rows_from_dump.py $Q/q0/r2sw
cp $Q/q0/r2sw/rows_32bcopy.safetensors $Q/q0/r2/rows_32b_rows_swapped.safetensors
tools/qwen35_phase0/run.py gen 32b_rows_swapped r2
$PY tools/qwen35_phase0/reel.py $Q/q0/review/d.mp4 "d2/32b=32B" "d2/v2=9B (v2)"
```

The few-step runs need no setting beyond `cases.json`: the engine finds
pi-H3 from the adapter and HyperFlow from the model (which is read with SSD
streaming here, not from an int8 cache).

Outputs go to `~/H3cApp-models/qwen35/q0/<case>/` (outside the synced
`~/Documents`). The encoder and a generation do not fit in 24 GB together:
run `encode.py` while nothing is generating.

### Fitting an own matrix (plan A.9)

The 32B's rows come from `build/bin/h3_text_rows_batch` (`tests/text_rows_batch.c`; `make build/bin/h3_text_rows_batch`): the engine's own tokenizer and text encoder, one prompt file after the other.

```sh
Q=~/H3cApp-models/qwen35; T="$HOME/Library/Application Support/H3cApp/Imported/MiniMax-H3 GGUF/Ref2VA"
./corpus.py $Q/fit/prompts 480
(cd ../../build/bin && ./h3_text_rows_batch "$T/tokenizer/tokenizer.json" "$T/text_encoder" $Q/fit/prompts $Q/fit/rows32)
./collect.py --model $Q/Qwen3-VL-2B --rows $Q/fit/rows32 --out $Q/fit/x_2b_keep
./fit.py --features $Q/fit/x_2b_keep --index $Q/fit/prompts/index.json --layers 28 --out $Q/fit/keys/2b_l28.safetensors
./apply.py --model $Q/Qwen3-VL-2B --key $Q/fit/keys/2b_l28.safetensors --tag vl2b --rows $Q/fit/rows32 d2 d2k
./run.py gen vl2b d2 d2k
```


### The engine's own encoders (plan Q1)

`H3_TEXT_PROJECTION` with `H3_TEXT_PROJECTION_ENCODER` now takes either
method: a small Qwen3-VL with a ClipProj or `fit.py` matrix (one or more
layers, `<d>` fed as the key says), or Qwen3.5 with the H3 projection and
`H3_TEXT_PROJECTION_LORA` (BF16 release or an MLX affine conversion).

```sh
make -j8 h3_generate_cli build/bin/h3_qwen35_embed build/bin/h3_tokenize CCV_DIR=...
A=$Q/adapter
(cd ../../build/bin && ./h3_qwen35_embed $Q/Qwen3.5-9B $A/minimax_h3_qwen3.5_9b_projection_v2.safetensors \
    $A/minimax_h3_qwen3.5_9b_lora_v2.safetensors 1 @$Q/q0/d2/prompt.txt $Q/q1/d2_v2.safetensors)
$PY -I rows_diff.py $Q/q1/d2_v2.safetensors $Q/q0/d2/rows_v2.safetensors     # engine vs encode.py
$PY -I tokens_check.py $Q/Qwen3.5-9B ../../build/bin/h3_tokenize $Q/fit/prompts/*.txt
./run.py gen ev2 tja2          # the engine computes the rows (run.py's ENGINE table)
./run.py gen evl4b28 tstation
```

| File | |
|---|---|
| `rows_diff.py` | Two files of text rows: per-row cosine and relative difference, the token IDs compared. |
| `tokens_check.py` | The engine's tokenizer against transformers' on text files. |
