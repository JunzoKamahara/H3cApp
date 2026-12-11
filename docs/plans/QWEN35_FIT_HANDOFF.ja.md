# 行列を M4 Max で求めるための受け渡し（2026-11-27）

`QWEN35_ENCODER_PLAN.ja.md` の付録 A.9 の作業（小さい Qwen3-VL から H3 の 32B の条件へ写す行列を、自分で求める）を、M4 Max の別のセッションで行うための一式と手順。M5（24 GB）の側は、Q0b の残りと、できた行列での生成・聞き取りを受け持つ。

## 1. 何をするのか

- H3 の動画モデルは、Qwen3-VL-32B の 50 層目の出力（1 トークンごとに 5,120 個の値の行）を条件として読む。
- 小さい Qwen3-VL（2B・4B）は、32B と同じトークナイザなので、同じ文から同じ数の行が出る。小さいモデルの行を 32B の行へ写す行列を、リッジ回帰（式で解く。学習はしない）で求める。
- 求めた行列が、公開のもの（Qwen3.5 用。英語の文章の行で近さ 0.91〜0.93、投影＋LoRA は 0.957）より 32B に近いか、特に日本語と台詞の行でどうかを測る。

## 2. 受け渡すもの

M5 の `~/H3cApp-models/qwen35/handoff/` に置いてある。

| ファイル | 中身 | 大きさ |
|---|---|---|
| `qwen35-q0.patch` | エンジンと道具の変更の全部（22 ファイル）。`main` の `c28a678` に当てる | 140 KB |
| `QWEN35_FIT_HANDOFF.ja.md` | この文書 | — |
| `QWEN35_ENCODER_PLAN.ja.md` | 計画書の写し（未コミットの版。経過は付録 A.5〜A.9） | — |
| `q0_rows32/` | 照合用。M5 のエンジンが書いた、試験の 17 件の 32B の条件（§5 で使う） | 17 MB |

このほかに、M4 Max の側で要るもの:

| もの | 入手 | 大きさ |
|---|---|---|
| H3 の 32B のテキストエンコーダとトークナイザ | **M5 のものを Mac Studio に渡し済み**（2026-11-27 の利用者の知らせ）。`text_encoder/` と `tokenizer/` の 2 つのフォルダがそろっていることを確かめる。`fit_all.sh` の `H3` に、その 2 つが入っている場所を渡す | 18.2 GB |
| `Qwen/Qwen3-VL-2B-Instruct`・`Qwen/Qwen3-VL-4B-Instruct` | Hugging Face からダウンロード（M5 から写してもよい） | 4.0 GB・8.3 GB |

- **32B は、M5 と同じファイルを使う。** 行列は「アプリが実際に使う 32B の条件」に合わせるため。M5 のものは `qwen3vl_32b_minimax_h3-Q4_K_M.gguf`（18,218,065,024 バイト、SHA-256 `11e6efe70a57ce7f4838c47bdbd1a1c4b8ce10e2b7747f1b065990b70f4b05fc`）。
- トークナイザのフォルダには、`tokenizer.json` と `tokenizer_config.json` の両方が要る（後者が `<d>`・`</d>` を特別なトークンにする）。
- パッチの代わりに、ブランチ `qwen35-q0` にコミットして push する方法もある（M4 Max では fetch するだけになる）。指示があれば M5 の側で行う。

## 3. M4 Max の側の準備

```sh
# 1) エンジン。H3cApp のリポジトリの c28a678 から作業ツリーを作って、パッチを当てる
cd <H3cApp のリポジトリ>
git fetch origin
git worktree add -b qwen35-q0 ~/H3cApp-models/qwen35/src c28a678
cd ~/H3cApp-models/qwen35/src
git apply <受け取った>/qwen35-q0.patch
make build/bin/h3_text_rows_batch        # CCV_DIR は要らない（テキストエンコーダだけ使う）

# 2) Python（M5 で動かした版: Python 3.12、torch 2.15.0、transformers 5.23.0、
#    safetensors 0.8.0、numpy 2.5.4、tokenizers 0.23.3、huggingface_hub 2.4.0）
python3.12 -m venv ~/H3cApp-models/fit-venv
~/H3cApp-models/fit-venv/bin/pip install torch==2.15.0 transformers==5.23.0 safetensors numpy tokenizers huggingface_hub

# 3) 小さいモデル
~/H3cApp-models/fit-venv/bin/hf download Qwen/Qwen3-VL-2B-Instruct --local-dir ~/H3cApp-models/qwen35/Qwen3-VL-2B
~/H3cApp-models/fit-venv/bin/hf download Qwen/Qwen3-VL-4B-Instruct --local-dir ~/H3cApp-models/qwen35/Qwen3-VL-4B
```

- `~/Documents` は Google Drive に同期されるので、重み・特徴・出力は `~/H3cApp-models` の下に置く。
- 空きは 40 GB ほど見ておく（32B 18.2 GB、小さいモデル 12.3 GB、特徴 9.4 GB、条件 0.6 GB）。

## 4. 手順

`tools/qwen35_phase0/fit_all.sh` が、段を 1 つずつ行う。場所が既定と違うときは、環境変数で渡す。

```sh
cd ~/H3cApp-models/qwen35/src/tools/qwen35_phase0
export PY=~/H3cApp-models/fit-venv/bin/python
export H3="$HOME/Library/Application Support/H3cApp/Imported/MiniMax-H3 GGUF/Ref2VA"   # text_encoder/ と tokenizer/ のある所
# FIT（出力。既定 ~/H3cApp-models/qwen35/fit）、VL2B、VL4B、COUNT（既定 480）も同じように変えられる

./fit_all.sh prompts    # 合わせ用のプロンプトを書く
./fit_all.sh rows32     # 32B の条件を集める（エンジン。GPU）
./fit_all.sh collect    # 2B・4B の層の出力を集める（PyTorch。GPU）
./fit_all.sh sweep      # 行列を解いて、近さを比べる（CPU）
```

| 段 | すること | 出るもの | 目安 |
|---|---|---|---|
| `prompts` | 語の表から、決まった乱数でプロンプトを作る。どの Mac でも同じファイルになる | `fit/prompts/` に 496 本（合わせ用 479 本＋試験の 17 件）。全ファイルを名前順につないだ SHA-256 の先頭は `dcf3f8b08ae54e9a` | 数秒 |
| `rows32` | エンジンの 32B で、1 本ずつ条件とトークンの番号を書く。済んだものは飛ばすので、止めても続きから始められる | `fit/rows32/<名前>.safetensors`（約 5.6 万行、0.6 GB） | **M5 では 1 本あたり約 5.6 秒**（125 トークン前後の文。ほかに GPU を使うものが無いとき）。496 本で 45〜50 分。2 つ同時に動かすと 1 本 27 秒まで落ちたので、ほかの GPU の仕事と重ねない。M4 Max での時間は、最初の 10 本の表示（`10 of 496 done … s`）で見積もる |
| `collect` | 2B・4B の 9 つの層の出力を、`<d>` の扱い 2 通りで集める | `fit/x_2b_keep`・`x_2b_quotes`・`x_4b_keep`・`x_4b_quotes`（計 9.4 GB） | M5 の CPU で 1 本 5 秒。GPU ならずっと速い |
| `sweep` | 下の表の組み合わせを解く。行列は書かず、近さの報告だけ書く | `fit/reports/<名前>.txt`・`.json` | 1 つ数十秒〜数分 |

`sweep` が比べるもの:

| 何を | 組み合わせ |
|---|---|
| 1 層ずつ | 2B: 0・8・12・16・20・24・26・27・28。4B: 0・8・16・20・24・28・32・35・36（最後の番号は、最終の正規化を通した出力） |
| 複数の層 | 2B: 16＋28、0＋28、0＋16＋28、0＋12＋20＋28、0＋8＋16＋24＋28。4B も同じ考え方 |
| `<d>` の扱い | そのまま入れる（keep）と、引用符に替えて入れる（quotes） |
| 標準化の有無 | `--plain`（公開の行列と同じ式）との比較 |
| プロンプトの数 | `--part 0.5`（半分で合わせる）。半分と全部で近さがまだ伸びるなら、プロンプトを増やす価値がある |

追加の 1 本は `./fit_all.sh one <特徴> <層> [fit.py のオプション]`。

**行列を書き出す**（持ち帰る候補が決まったら）:

```sh
mkdir -p $FIT/keys
$PY fit.py --features $FIT/x_2b_keep --index $FIT/prompts/index.json --layers 28 \
    --out $FIT/keys/vl2b_L28.safetensors --report $FIT/keys/vl2b_L28.json
```

## 5. M5 との照合（`rows32` のあとに 1 回）

同じ 32B・同じエンジンなので、試験の 17 件の条件は M5 のものとほぼ同じになるはずである。

```sh
$PY compare_rows.py $FIT/rows32 <受け取った>/q0_rows32
```

- トークンの番号は、全部同じでなければならない。違えば、トークナイザのフォルダが違う（`tokenizer_config.json` が無い、など）。
- 行は、GPU が違うので 1 ビットまで同じとは限らない。コサインの最小が 0.999 を下回るなら、32B のファイルが違うことを疑う。

## 6. 報告の読み方と、判定の目安

`fit.py` は、λ ごとに「合わせに使わなかった 1 割のプロンプト」での近さを出し、いちばんよい λ を選んで、種類ごとの近さを出す。

| 出る値 | 意味 |
|---|---|
| `cos median`・`p10`・`min` | 32B の行とのコサイン類似度（行ごと）の中央値、下から 1 割の値、最小 |
| `scaled` | チャネルごとに尺度をそろえてから測ったコサイン。値の大きい少数のチャネルに引かれない見方 |
| `norm` | 行のノルムの比（1 に近いほどよい） |
| `held <種類>` | 合わせに使わなかったプロンプトの、種類ごとの値。`inside <d>` は台詞の中の行、`tags` は `<d>`・`</d>` の行 |
| `q0_<件>` | 試験の件（手で書いた別の文。合わせには入れていない） |

見るところ:

1. **英語の文章の行**（`held en`、`q0_e3`）が 0.957 以上か。投影＋LoRA（Qwen3.5-9B）の値で、日本語の台詞をかなで正しく話せた水準である。公開の行列は 0.91〜0.93 で、かなでも音が欠けた。
2. **日本語の行と、台詞の中の行**（`held ja`、`held ja_line inside <d>`、`held kana_line inside <d>`、`q0_d2 inside <d>`、`q0_d2k inside <d>`、`q0_j1`）。Qwen3.5 では区切りが違って測れなかった値で、今回の一番の関心である。
3. **2B で足りるか、4B が要るか。**
4. **複数の層で上がるか。** 上がり方が小さければ、1 層のほうがよい（1 層・正規化なしの行列は、いまのエンジンの `H3_TEXT_PROJECTION` でそのまま読める）。
5. **合わせすぎていないか。** `fitted`（合わせに使った行）と `held out` の差が大きい、`--part 0.5` との差が大きい、試験の件だけ低い、のどれかなら、プロンプトが足りないか、言い回しが狭い。`COUNT` を増やすか、`corpus.py` の語の表を広げる。

**比べる基準**（M5 で、同じ定義で測った Qwen3.5 の値。Qwen3.5 は区切りが違うので、文字の位置が一致する行だけを比べた。計画書の付録 A.9）:

| 報告の行 | 9B＋投影＋LoRA | 9B＋行列（公開） | 2B＋行列（公開） |
|---|---|---|---|
| `q0_e3` | 0.957 | 0.926 | 0.914 |
| `q0_e1`・`q0_e2` | 0.795・0.886 | 0.809・0.864 | 0.789・0.826 |
| `q0_j1`・`q0_j2` | 0.858・0.813 | 0.635・0.619 | 0.721・0.712 |
| `q0_d1 inside <d>`（英語） | 0.935 | 0.869 | 0.859 |
| `q0_d2 inside <d>`（漢字） | 0.866 | 0.783 | 0.725 |
| `q0_d2k inside <d>`（かな） | 0.853（正しく聞こえる） | 0.789（一部欠ける） | 0.720（もっと欠ける） |
| `q0_d1`・`q0_d2`（台詞の外） | 0.970・0.965 | 0.945・0.935 | 0.939・0.925 |

- 台詞の中の値は、Qwen3.5 では半分ほどの行でしか測れていない。Qwen3-VL の小さい版は全部の行で測れるので、少しずれる。
- **目安**: 英語の文章の行で 0.957 以上、かなの台詞の中で 0.85 以上、日本語の文（`q0_j1`）で 0.86 以上。

近さの数字だけでは決めない。よい候補は M5 に持ち帰って、台詞の件を生成して聞く（M5 では `keys_gen.sh` が条件作りから音つきの動画まで行う）。

## 7. 持ち帰るもの

| もの | 大きさ |
|---|---|
| `fit/reports/` の全部 | 小さい |
| `fit/keys/` の候補の行列と報告（2B の 1 層で 42 MB、4B の 1 層で 52 MB、層の数に比例） | 数十〜数百 MB |
| 道具や語の表を変えたなら、その差分（`git diff`） | 小さい |

M5 の側では、`apply.py` で試験の件の条件を作り、`run.py gen <名前>` で生成する。M4 Max で生成までやるなら、`CCV_DIR=<ccv-mfa の場所> make build/bin/h3_generate_cli` と、アプリの注意のキャッシュ（`run.py` の先頭の `CACHE`）が要る。

## 8. 守ること

- ComfyUI のノード（`ComfyUI-Qwen3.5-H3`、`ComfyUI-H3-Text-Encoders`）のコードは GPL-3.0 なので写さない。式と公開の説明だけを使う。
- llama.cpp、MLX の実行系、Ollama は使わない。参照の計算は PyTorch、製品は自前のエンジン。
- ダウンロードは、そのセッションで利用者の許可を得てから。コミットと push は、利用者が言ったときだけ。
- 画像つきの入力（参照画像、最初と最後の画像）は、今回の合わせに入っていない。文章だけである。
- 素の Qwen3-VL の埋め込みの表では、`<d>`（151669）と `</d>`（151670）は使われていない同じ中身の行である。`quotes` はその代わりに「“」「”」を入れる。

## 9. 別のセッションへの最初の指示（例）

> `docs/plans/QWEN35_FIT_HANDOFF.ja.md` と `docs/plans/QWEN35_ENCODER_PLAN.ja.md` の付録 A.5〜A.9 を読んで、受け渡しの手順のとおりに、Qwen3-VL-2B・4B から H3 の 32B の条件へ写す行列を求めてください。準備（§3）、4 つの段（§4）、M5 との照合（§5）の順に進め、§6 の見るところに沿って結果をまとめ、持ち帰る行列の候補を挙げてください。ダウンロードは Qwen3-VL-2B と 4B を許可します。コミットはしないでください。

## 10. いまの状態（M5 の側）

| もの | 状態 |
|---|---|
| `h3_text_rows_batch` | 試験の 17 件で動かした。文章だけの 8 件は、既存の書き出し（`H3_TEXT_INPUT_DUMP`）と 1 ビットまで同じ。トークンの番号は、transformers で H3 のトークナイザのフォルダを読んだものと同じ。これが `q0_rows32/` |
| `corpus.py` | 動かした（496 本。別の Python でも同じファイルになることを確かめた） |
| `collect.py`・`fit.py`・`apply.py`・`fit_all.sh`・`compare_rows.py` | 試験の 8 件（895 行）の小さなデータで、CPU で通した。数字に意味のある規模では、まだ動かしていない |
| パッチ | まっさらな `c28a678` に当たることを確かめた |
| エンジンでの読み込み | `fit.py` の 1 層の行列（`tap` つき）を、エンジンの `H3_TEXT_PROJECTION` の経路にそのまま渡して確かめた。2B・4B とも読め、PyTorch（`apply.py`）との差は行ごとの中央値で 0.75〜0.84%（BF16 の丸めの大きさ）、先頭の行は 1 ビットまで同じ。**1 層・正規化なし（最後の番号以外の層）の行列は、エンジンでそのまま使える** |
