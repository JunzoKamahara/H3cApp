# CodecOPSD 計画書・仕様書 1.1 の照合結果

2026年12月7日。対象はH3cApp v0.13.2（`9feeb19`）、上流CodecOPSD `8458195`、公開LoRA（Ref2VA `bbed851`、H3-Image `7e5fbd6`）、ローカルのComfyUI 0.30.0（`comfy/ldm/minimax/vae.py`）。重み本体は取得していない（ヘッダーのみRange取得）。

## 1. 記述どおりだった項目

| 項目 | 照合結果 |
|---|---|
| 公開LoRA | 両ファイルとも2,620,463,888バイト、F32・592テンソル、ヘッダー72,456バイト。メタデータは `lora_alpha=128.0, gazer=codec, vlm_drop=true` のみ。ブロック0–48は6投影、49はK/Vのみ。テンソル名・shape・オフセット表は2ファイルで完全に同一。LFS SHA-256とrevisionは仕様書§8.1の値と一致（2026-12-07時点のmain） |
| 投影の形 | A=[128,in]、B=[out,128]。Q/K/V 5376→7168、out 7168→5376、FC1 5376→28672、FC2 14336→5376。H3cAppの `H3_LORA_HIDDEN/INNER/FFN` と一致 |
| LoRAの挿入位置 | 上流は `nn.Linear` の出力に `scale·B(A(x))` を参照行だけ加える（`ReferenceRowLoRALinear`）。Q/KはRMSNorm・RoPE前、FC1はSwiGLU前、FC2は残差ゲート前。scale=alpha/rank=1 |
| マスク規則 | `codec.py` と `codec_pruning.yaml`：閾値（動き≥、残差>）、解像度補正の2式、動画のpriority drop（`r·(1+m)`、平均順位、全同値は0、`max(1, round((1-drop)·n))` はPythonの偶数丸め、同点は元行順）、`select: max`、全消去は先頭1行、VLM画像は閾値×0.25と和集合、動画はDiTマスク再利用 |
| 17フレーム区画 | `frame_groups`（MINIMAX_H3=(4,17)）。22枚は `[0,1,5,9,13,17,18]`、17n+5枚は5n+2区画。H3cAppの `h3_video_latent_t` と同じ数 |
| 時間長の表（5/22/56/124枚） | 参照VAE `(F+3)/4` は2/6/14/31、上流マスク・生成側は2/7/17/37。`tests/test_codecopsd.c` で固定 |
| 参照動画の長さ | `h3_plan_generation.c` は参照動画を17n+5枚に切り詰める（`while (frames % 17 != 5) frames--`） |
| レイアウトの行番号 | `h3_host.c` の516行（画像）・565行（動画の視覚部分）が `H3_SEG_REF_IMAGE`、500・528・550行が `H3_SEG_REF_AUDIO`。動画の音声行はその動画の視覚行の**前**に出る |
| 条件ノイズ | `h3_augment_span` は要素単位の `0.999f*x + 0.001f*z`。各視覚参照は同じseed、参照音声はseed+1から開始。patchify済みの行（96要素）に加算され、キャッシュはaugmentation前 |
| PCGスキップ | 元行 `r` の先頭は `96r` 要素目で、Box–Mullerの対の境界に乗る。LCGのjump-aheadで再開した値は密な計算と全バイト一致（5 seed×97行×96要素×4種のマスク） |
| VLM側（上流 `vlm_drop.py`） | 98–105行で全テキスト＋保持視覚の行マスク、106行が埋め込み、107行が計算済み `position_ids[..., rows]`、108–109行がattention maskと視覚位置マスク、110行がDeepStack、113行で言語モデル直前のフックを登録。呼び出し元568–579行、DiT側604–616行も記述どおり |
| Qwen座標（T05） | `h3_multimodal.c` の `build_positions` は視覚span終了後のテキストを `start + max(merged_h, merged_w) + offset` から振る。2×3例の期待値 `(2,2,2),(2,2,3)`、終了・次テキスト `5,6` を確認 |
| 上流の速度 | モデルカードの「平均約70%削減・デノイズ1.87倍、最大8.4倍」。8.4倍は画像2枚＋動画3本、768×1344、243フレーム、Pika H3 Flex 6ステップ、B200、動画は90%のpriority drop |
| 音声 | Ref2VA設定は `audio: silent`（無音latent・t=1、生成しない）、学習も無音行。`consumer_gpus.md` の音声生成はオプション（既定オフ） |

## 2. 計画・仕様に影響する差異

1. **現行の参照動画エンコードは標準実装と異なる。** ComfyUI 0.30.0の `MiniMaxH3VideoVAE.encode` は複数フレーム入力を必ず17枚単位に分け（末尾は最終フレーム反復で17枚に補充）、クリップごとに独立にエンコードし、最後の3 latentを捨てる。上流CodecOPSDのdiffusers経路も同じ。v0.13.2は参照動画を1本の因果ストリームとして `ceil(F/4)` 個にエンコードし、RoPEは5区画周期（`h3_frame_per_token[index % 5]`）で振る。したがって§6のA/B比較は、CodecOPSDとは独立した既存挙動の修正候補でもある。なお `h3_video_encoder.c` の分割経路（因果性により末尾の補充はそれ以前のlatentを変えない、という注記と実装）と、継続生成の17枚区間処理（`h3_references.c` 127–164行）は再利用できる。
2. **LoRAの学習条件とH3cAppの既定の参照解像度が離れている。** 学習は基本サンプラーの16ステップrollout（shift 12）、出力は主に480×640・480×832、56／124フレーム。上流パイプラインは参照画像を短辺1024〜2048に拡大縮小して読み、画像の残差閾値1.5も短辺1024で定義されている。H3cAppの既定は参照画像を出力と同じ面積に合わせる（672×384出力なら約252行）。人物2枚・672×384の最初の試験は分布外であり、`reference_image_size = max`（短辺上限2048）の群を加えないと「LoRAが効かない」と「解像度が学習と違う」を区別できない。
3. **少数ステップへの適用は上流でもzero-shot。** 上流Ref2VAの既定サンプラーはPika H3 Flex（rank 128・全行LoRA・6呼び出し）で、CodecOPSD LoRAはそのまま重ねている（設定のコメント「runs on each unchanged (zero-shot)」）。pi-H3 1.5での利用も同じ位置づけ。
4. **利用条件。** 上流コードは研究用途のみ無償で、商用利用には別途許諾が必要（LICENSE §1–2）。公開LoRAは各ベースモデルのMiniMax Community Licenseに従う（NOTICE）。codec readerはFFmpeg 5.1改変版で、LGPL 2.1以上（計画書の「GPL」の記述は対象範囲が異なる）。設定ファイルは移植時の引用を求めている。H3cAppでの独自実装は上流コードの複製に当たらないが、方式の出典表記と配布形態（商用に当たるか）の確認は別に必要。
5. **画像の参照latent。** 上流パイプラインは画像を事後分布からサンプル（seed 42、float16）、動画は平均。H3cAppとComfyUIは画像・動画とも平均。全保持での上流との数値一致は画像について期待できない。
6. **VLMの動画ブロック区間。** 上流はブロック `b` を「前ブロック最後のサンプル枚+1」から「このブロック最後のサンプル枚」までの元フレームに対応させ、H3区画の和を取る（`vlm_drop.py` 83–87行）。仕様書§5.1の「そのブロックが覆う元フレーム区間」はこの定義で実装する。
7. **スキップされたマクロブロック。** 上流はx264がスキップしたマクロブロックの動き・残差を0として集約する。自前方式（§4.2）にはこの扱いがない。静止背景の動画で保持率の差として現れる見込み。

## 3. 単位0・1の土台（ビルドと試験のみ、GPU不要）

- `src/core/h3_codecopsd.{c,h}`：17枚区画、レイアウト短縮（参照ごとのkeep mask、任意のテキストkeep、元行の写像、参照ごとのLoRA対象区間、条件行の写像）、行・Qwen座標の抽出、保持行だけのaugmentation。
- `h3_rng_advance`（LCG jump-ahead）と `h3_augment_draws`（augmentationの式を1か所に集約）を `h3_host.c` に追加。v0.13.2の `h3_augment_conditions` とは5 seedで出力の全バイト一致。
- `tests/test_codecopsd.c`（`make test` に追加）：8,889 checks。§3.2の18→14行の例、実際のRef2VAレイアウト（参照音声が2参照の間に入る例）、全保持で元と同一、不正マスクの拒否、PCG、T05。既存 `h3_tests` 621,866 checksも通過。

未実施：生成本体への接続（T01／T02の実生成）、LoRA、自前マスク、参照動画の17枚方式、M5での計測。
