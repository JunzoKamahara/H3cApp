# CUDA の機械の ComfyUI で、Qwen3-VL 用の Plato's Key を試す手順（2026-11-28）

`kamahara/Qwen3-VL-PK-MiniMax-H3`（Hugging Face、revision `7fd37b0104f3f8ed055de9b50946be33554a843a`）の行列が ComfyUI で使えるかを確かめる。これまでは Mac 専用の H3cApp でしか試していない。

この文書だけで作業できるように書いてある。人が手で進めても、この機械の Claude のセッションに渡してもよい。

## 1. 何を確かめるか

H3 の動画モデルは、テキストエンコーダ（Qwen3-VL-32B-Instruct の 50 層目の出力）の行を条件として読む。公開した行列は、Qwen3-VL-4B・2B の途中の層の出力をこの行へ写す。

確かめることは 3 つ。

1. **ComfyUI のノードで読めるか。** 読めない場合は、どこで止まるか（エラーの文）。
2. **読めた場合、H3cApp と同じ行になるか。** 同じプロンプトの行を書き出し、この一式の基準の行（H3cApp のエンジンが出したもの）と比べる。
3. **動画と音が H3cApp と同じ傾向になるか。** 32B のエンコーダで作った動画と並べる。特に、駅のプロンプトの日本語の台詞（漢字）が正しく話されるか。

ノードによっては、次の点で合わないおそれがある。どれに当たったかを記録する。

- 元のモデルが Qwen3-VL である（先行者の行列は Qwen3.5 か Gemma 4）。
- 途中の層（4B は 28 層目、2B は 20 層目）を、最終の正規化をかけずに取る。ノードが隠れ状態に RMSNorm をかけると、行が合わなくなる。
- 先頭の行を、行列のファイルの `sink_out`（32B で測った値）で置き換える。ノードは、自分の値を戻す設定（`inject_token0_sink`）を持っている。
- 4 層の行列は、層の並びを `donor_layers` で書いている。この書き方は、先行者の形式には無い。
- H3 の台詞タグ `<d>`・`</d>` を、1 つずつのトークン（ID 151669・151670）として通す必要がある。素の Qwen3-VL のトークナイザーは、`<d>` を文字として 3 トークンに切ってしまう。

## 2. 一式の中身

| 場所 | 中身 |
|---|---|
| `prompts/` | 試すプロンプト 5 件（下の表） |
| `reference/<件>_4b.safetensors`・`_2b`・`_4b4layer` | H3cApp のエンジンが、公開した 3 本の行列で出した行（`embedding` BF16 [行, 5120]、`ids` I32） |
| `reference/<件>_32b.safetensors` | H3 自身の 32B の行（同じ形） |
| `clipproj/h3capp_qwen3vl_4b_tap28.safetensors`・`…_2b_tap20` | 同じ行列の、ClipProj に近い形（`W`・`mean_in`・`std_in`・`mean_out`・`std_out`・`sink_out`、メタデータ `tap`）。公開はしていない。ClipProj のノードで試すとき用 |
| `custom_nodes/h3capp_rows/` | ComfyUI の CONDITIONING をファイルに書き出すノード（この確認のために書いたもの） |
| `tools/compare_comfy.py` | 書き出した行を、基準の行と 32B の行に照らす |
| `tools/rows_diff.py` | 行のファイルを 2 つ比べる |

| 件 | 中身 | シード |
|---|---|---|
| `ten1` | 英語の地の文（桟橋の大道芸人） | 33 |
| `tenl` | 英語の台詞のある駅の場面 | 20261128 |
| `tja1` | 日本語の地の文（閉店後の花屋） | 28 |
| `tstation` | 日本語の台詞（漢字）のある駅の場面 | 20261128 |
| `tstationk` | 同じ台詞をかなで書いたもの | 20261128 |

- 駅の 3 件では、荷物を運んでいる人が「半分持つよ」と言う。台詞と話し手の組み合わせとしてはおかしいが、エンコーダを比べるには差し支えない。
- H3cApp で動画を作ったときの設定は、672×384、124 コマ（駅の 3 件は 141 コマ）、20 ステップ。

## 3. 準備

### 3.1 ComfyUI とノード

- ComfyUI は最新のものを使う。MiniMax H3 を読める版が要る。
- 入れるノードは次の 3 つ。

| ノード | 入手 | ライセンス | 使い道 |
|---|---|---|---|
| ComfyUI-H3-Text-Encoders | `https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders` | GPL-3.0 | Plato's Key の形式のファイル。主に「Plato's Key Load Any HF Text Encoder (H3)」で試す |
| ComfyUI-ClipProj | `https://github.com/nicolab28/ComfyUI-ClipProj` | MIT | `clipproj/` のファイル |
| h3capp_rows | この一式の `custom_nodes/h3capp_rows` を `ComfyUI/custom_nodes/` に写す | — | 行の書き出し |

- 入れ方は、それぞれの README のとおり（`custom_nodes` に clone して、`pip install -r requirements.txt`）。
- GPL のノードは使うだけにする。コードを写したり書き換えたりはしない。

### 3.2 モデル

| もの | 入手 | 置き場所 |
|---|---|---|
| 公開した行列 3 本 | `hf download kamahara/Qwen3-VL-PK-MiniMax-H3 --revision 7fd37b0104f3f8ed055de9b50946be33554a843a --local-dir <作業場所>/pk` | `qwen3-vl/*.safetensors` を `ComfyUI/models/clip_projections/` へ |
| `clipproj/` の 2 本 | この一式 | `ComfyUI/models/clip_projections/` |
| Qwen3-VL-4B-Instruct・2B-Instruct（transformers の形、BF16） | `hf download Qwen/Qwen3-VL-4B-Instruct`（8.9 GB）、`Qwen/Qwen3-VL-2B-Instruct`（4.3 GB） | HF のキャッシュ。HF のモデルを読むノードと、§4 の比較に使う |
| ComfyUI の形の Qwen3-VL-4B | ClipProj の README によれば、`Comfy-Org/Krea-2` の `text_encoders/qwen3vl_4b_fp8_scaled.safetensors`（fp8） | `ComfyUI/models/text_encoders/`。ClipProj で試すとき用 |
| MiniMax H3 の ComfyUI 版（動画モデル、VAE、32B のテキストエンコーダ） | `Comfy-Org/MiniMax-H3` | ComfyUI の README のとおり。§7 の動画で使う |

- 公開した行列の SHA-256 は、リポジトリの `SHA256SUMS` と照らす。
- ダウンロードが大きいもの（MiniMax H3 本体）は、§7 に進むときだけでよい。

## 4. 段階 0: transformers だけで、CUDA で同じ行になるか

ComfyUI の前に、公開した実装例がこの機械でも H3cApp と同じ行を出すかを見る。ここが合わなければ、そもそもの前提が崩れている。

```sh
cd <作業場所>
for c in ten1 tenl tja1 tstation tstationk; do
  for k in "4b qwen3vl_4b" "2b qwen3vl_2b" "4b4layer 4layer_qwen3vl_4b"; do
    set -- $k
    python pk/examples/encode_prompt.py pk/qwen3-vl/minimax_h3_32b_pk_ridge_$2.safetensors \
        "$(cat comfy_check/prompts/$c.txt)" out/${c}_$1_transformers.safetensors
    python comfy_check/tools/compare_comfy.py out/${c}_$1_transformers.safetensors comfy_check/reference $c $1
  done
done
```

- ファイル名の組み合わせに注意する。4 層の行列は `minimax_h3_32b_pk_ridge_4layer_qwen3vl_4b.safetensors` で、`4layer` が `pk_ridge` の直後に入る。上のループの `$2` はこの名前に合わせてある。
- `encode_prompt.py` は、CUDA があれば CUDA で計算する。

**目安:** 「ComfyUI vs H3cApp」の行（ここでは transformers と H3cApp の比較）について、

- 行の数が同じで、`<d>` の位置も同じであること。
- コサインの中央値が 0.999 以上で、相対差の中央値が 2% 未満であること。Mac（MPS）と CUDA では BF16 の計算が少し違うので、完全には一致しない。

## 5. 段階 1: Plato's Key のノード（ComfyUI-H3-Text-Encoders）

1. 「Plato's Key Load Any HF Text Encoder (H3)」で、元のモデルに `Qwen/Qwen3-VL-4B-Instruct`、行列に `minimax_h3_32b_pk_ridge_qwen3vl_4b.safetensors` を選ぶ。
2. プロンプトをつないで CONDITIONING を作り、「H3cApp: Save conditioning rows」につなぐ。`name` は `tstation_4b_pk` のようにする。
3. 実行すると、`ComfyUI/output/h3capp_rows/<name>.safetensors` ができる。次で比べる。

   ```sh
   python comfy_check/tools/compare_comfy.py ComfyUI/output/h3capp_rows/tstation_4b_pk.safetensors comfy_check/reference tstation 4b
   ```

4. ノードの設定を変えて、どれが H3cApp に合うかを見る。設定の名前はノードの版で違うことがある。画面にあるもので試す。
   - 層の指定：28（または、ファイルのメタデータに任せる）
   - 隠れ状態の正規化（`layer_norm_hidden_state` など）：オン・オフ
   - 先頭の行を戻す（`inject_token0_sink`）：オン・オフ
5. 2B（`…_qwen3vl_2b`、20 層目）と 4 層（`…_4layer_qwen3vl_4b`）でも同じことをする。4 層の行列は読み込みで断られるかもしれない。その場合は、エラーの文をそのまま記録する。
6. プロンプトは、最低でも `tstation`（`<d>` あり）と `ten1`（`<d>` なし）の 2 件を試す。

**見るところ:**

- **行の数:** H3cApp と違っていれば、トークンの切り方か定型文が違う。`<d>` が 3 トークンになっていれば、`tstation` だけ数が増える。
- **先頭の行のノルム:** 32B の行では約 15,000。ノードが別の値を戻していれば変わる。
- **行のコサイン:** 正規化をかけると、大きく下がるはず。

## 6. 段階 2: ClipProj のノード

1. ComfyUI の CLIP の読み込みで、`qwen3vl_4b_fp8_scaled.safetensors` を読む。
2. ClipProj のノードに `clipproj/h3capp_qwen3vl_4b_tap28.safetensors` を渡す。ノードの名前と入力のつなぎ方は、ClipProj の README を見る。
3. §5 と同じように行を書き出し、`compare_comfy.py … 4b` で比べる。
4. 2B 用の `…_2b_tap20` は、ComfyUI の形の Qwen3-VL-2B があるときだけ試す。

- ComfyUI の 4B は fp8 なので、BF16 で合わせた行列とは少しずれる見込み。コサインの中央値が 0.99 前後でも、動画で差が出るかは §7 で見る。
- このファイルは `tags: keep`（`<d>` を ID 151669 のまま通す）で合わせてある。ClipProj のノードが `<d>` をどう切るかも、行の数で分かる。

## 7. 段階 3: 動画と音

§5 か §6 で行が H3cApp とおおむね合った経路について、MiniMax H3 の ComfyUI の流れで動画を作る。

- 比べる 2 本:
  - (a) 32B のテキストエンコーダ（MiniMax H3 の標準の構成）
  - (b) 行列の経路
- 件と設定:
  - `tstation`・`ten1`・`tja1` の 3 件。時間があれば `tstationk` と `tenl` も。
  - 大きさ・コマ数・シードは §2 の表のとおり。ステップは 20、サンプラーと CFG はそれぞれの流れの既定値。
- 見ること:
  - 絵が文のとおりか。
  - `tstation` の台詞「…重かったら半分持つよ」の読み方。
  - 英語の台詞の聞き取りやすさ。
- H3cApp での結果（参考。4B・28 層目の行列で作ったもの）:
  - 漢字の台詞は、最初の語だけ違い、ほかは正しかった。
  - かなの台詞は正しかった。
  - 英語の台詞は早口だった。
  - 日本語の地の文（`tja1`）は、32B と同じく文のとおりにならない。

## 8. 返してほしいもの

`comfy_check_result/` にまとめて、M5 に戻す（NAS の同じ場所でよい）。

- `report.md`。次の項目を書く。
  - 機械（GPU、VRAM、OS）
  - ComfyUI の commit、各ノードの commit か版、PyTorch と transformers の版
  - 試した経路ごとに、読めたか（読めなければエラーの文）、使った設定、`compare_comfy.py` の出力
  - 動画を見て聞いた結果
- 書き出した行のファイル（`h3capp_rows/*.safetensors`）。
- 段階 0 の出力（`out/*_transformers.safetensors`）。
- 作った動画と、ComfyUI のワークフローの JSON。

## 9. 判定の目安

| 結果 | 意味 |
|---|---|
| 行の数が同じで、H3cApp とのコサインの中央値が 0.999 以上 | ComfyUI でも H3cApp と同じ条件になる。モデルカードに、その経路と設定を書ける |
| 行の数は同じだが、0.99〜0.999 | fp8 や計算の違い。動画で差が見えなければ使える |
| 行の数が違う、または 0.99 未満 | 層、正規化、先頭の行、`<d>` のどれかが違う。どの設定で近づくかを記録する |
| 読み込めない | エラーの文を記録する。対応（ノードの版、ファイルの形）は M5 の側で考える |

- 公開したリポジトリには、何もアップロードしない。結果はまず M5 に戻す。
