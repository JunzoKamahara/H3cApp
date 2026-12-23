# Issue #19　外部テキスト条件（Phase 1a）

[Issue #19](https://github.com/JunzoKamahara/H3cApp/issues/19)：ComfyUI などで計算したテキスト条件を受け取り、内蔵テキストエンコーダを使わずに動画を生成する。ブランチ `issue19-external-conditioning`（v0.14.5・`2298ea9` から）。

## 方針（決定済み）

| 項目 | 決定 |
|---|---|
| 受け渡し | パス・ハンドルなし。multipart の `params`（JSON）と `positive_conditioning`（safetensors）を1回で送る |
| 形式 | `embedding` BF16 `[N,5120]`、任意の `tags` U8 `[N]`（形式1では全て1）、`__metadata__` は `format_version`=`1`・`target_space`=`minimax-h3-text-5120-pre-refiner`・`source_profile`=`qwen3-vl-32b-l50-pre-final-norm`・`modality`=`text` の4つだけ。上限2,048行 |
| 対象 | 通常H3（FL2VA）、文章由来の正条件1件、単発、追加LoRAなし。負条件・CFG・参照・連結・未知の設定は拒否 |
| 再現用データ | safetensors はプロジェクトに保存しない。正規化した条件のSHA-256・形式・出力元・行数と実効設定を記録する |
| ComfyUIノード | 本体の `tools/comfyui/` に置き、配布ZIPはそのフォルダだけ |
| 進め方 | C1（エンジン）の実機検証を確認してから C2（受信）以降へ。Phase 2・3 は保留 |

## C1　エンジン（実装済み）

- `h3_params` に `external_text_values`／`external_text_tags`／`external_text_rows`／`external_text_source` を追加（末尾。旧経路はゼロのまま）。環境変数は使わない。
- `h3_text_rows_parse`：メモリ上の safetensors を厳格に読む（ヘッダ長256 KiB以下、重複・未知キー拒否、dtype・shape、オフセットが先頭から末尾まで隙間・重なり・余りなく覆う、64bit の桁あふれ、非有限値、タグ、メタデータ）。
- `h3_text_rows_digest`：出力元・行数・幅・BF16・タグ（省略時は全1）の SHA-256。条件キャッシュのキーはこれだけで作る（プロンプト・パス・更新時刻を使わない）。クライアントから識別値は受け取らない。
- 計画・生成とも、外部条件ではプロンプトが空でよく、tokenizer を読まず、内蔵32Bの有無を調べず、テキスト重みを読まない。計画は必ず行い、失敗したら生成前に拒否する。メモリ見積もりのテキスト段は行とその複製だけ（32Bの見積もりに戻らない）。
- 同時指定の拒否：参照、先頭・末尾フレーム（とその潜在）、指定音声、続き、初期潜在、軽量テキストエンコーダ（`H3_TEXT_PROJECTION` を含む）、`H3_TEXT_ROWS_FILE`／`H3_TEXT_INPUT_DUMP`、CodecOPSD。
- 検証用：`h3_generate_cli` の `H3SPIKE_TEXT_ROWS=<file>`、`tools/issue19/dump_to_rows.py`（診断ダンプの `rows.bf16`・`tags.u8`・`inputs.txt` から変換。`prompt.txt` は読まない）、`tools/issue19/compare_latents.py`（H3LT の映像・音声を別々にバイト比較）。

### 単体試験

`make test` 全体が通過（失敗0。スキップは手元にない既存の試験データのみ）。

- `h3_text_rows_tests` 175件：正常（タグあり・なし・順序/空白/詰め物の違い・タグが先に格納・1行・2,048行）は同じ行なら同じ識別値、1要素・行数・出力元が違えば別の識別値。拒否は形式（短すぎ・ヘッダ長超過・末尾超過・JSON不正・JSON後の余計なバイト・データ不足/余り・`embedding`なし）、キー（重複・未知フィールド・余分なテンソル）、メタデータ（なし・版・空間・出力元・モダリティ・欠落・未知キー・重複・非ASCII・数値）、dtype/shape（F32・`[1,N,5120]`・5376幅・0行・2,049行・タグのdtype/数）、オフセット（逆順・不足・前の隙間・重なり・間の隙間）、数値（桁あふれ・先頭0・小数）、値（NaN・±Inf・タグ0/2）、要求（出力元不明・行なし・参照・先頭フレーム・指定音声・続き・初期潜在・軽量エンコーダ・環境変数・画像タグ・非有限値）。
- `h3_plan_tests` に4件追加：外部条件のテキスト段は行の複製分だけ、DiTの見積もりは同じ、ピーク段にならない。

### 実機比較（M5・24GB、2026-12-23）

モデルはアプリの標準 H3（GGUF、DiT Q4_K・32B Q4_K_M）、int8キャッシュ、672×384・49フレーム（56に揃う）・8ステップ・seed 1919。各試験は別プロセス。

| 試験 | 条件 | 結果 |
|---|---|---|
| A | 通常32B。条件をダンプ（35行） | 基準 |
| A′ | Aと同じ、ダンプなし（ほかに同条件2回） | 映像・音声潜在、RGB生フレームがAとバイト一致（4回とも） |
| B | Aのダンプを safetensors にして `H3SPIKE_TEXT_ROWS` で投入、プロンプトなし | 条件本体、映像潜在、音声潜在、RGB生フレーム、音声波形がAと一致 |
| B2 | Bのタグ省略版 | 識別値・結果ともBと同じ |
| C | 32Bの重みを含まない別構成（実モデルは消さずリンクで構成）、`tokenizer.json` は空ファイル、新しいプロセス | Aと一致。生成完走 |

- 比較の内訳：H3LT の映像（1,645,056バイト）・音声（23,808バイト）をバイト比較、`H3SPIKE_DUMP` の RGB 生フレームを `cmp`、`H3_DEBUG_HASHES` の text・denoised video/audio・audio waveform・rgb video が一致。
- C で tokenizer が一度も読まれていない根拠：同じ空の `tokenizer.json` で通常のプロンプト生成をすると tokenizer 読み込みで失敗する。外部条件では計画が必須で失敗を無視しないため、C の完走は計画・生成ともに tokenizer を読んでいないことを示す。32B の重みはフォルダに存在しない。
- MP4 は5本とも H.264 672×384・56フレーム・2.33秒、AAC 2.325秒。MP4 全体のバイト一致は合格条件にしていない（AAC はビット一致しない注記があり、アプリはXMPに日時を入れる）。
- テキスト段：A は tokenizer＋32B で約7.2秒、B・C は0.03秒。総時間は A 116.7秒、B 109.8秒、C 110.7秒（同条件の通常生成は115.6〜193.4秒のばらつきあり）。計画のピーク見積もりは A 8.5 GiB（テキストエンコーダ段）、B・C 5.2 GiB（ビデオデコーダ段）。

### 未確認

- 同じ条件で seed だけ変えた2本目の条件キャッシュ再利用（CLI は1回で終わるため。アプリ経路の C3 で確認する）。
- ComfyUI が実際に作った条件、アプリでのジョブ実行（C3 以降）。

## C2　受信（実装済み）

- 経路：`POST /api/generate` は `Content-Type` が `multipart/form-data` のときだけ大容量経路へ（`HTTPServer.StreamRoute.accepts`）。JSON は従来どおり1 MiBの経路。multipart の生成は画像アップロードと同じ厳しいHost規則を使う。
- パート：`params`（`application/json`、1 MiB以下、JSONオブジェクト）と `positive_conditioning`（`application/octet-stream` か `application/x-safetensors`、21,235,720バイト以下）を各1回。順序は自由、ファイル名は読まない。未知・重複・欠落・空・名前なしは400、パート超過413、型違い・型なし415。枠組みの規則（先頭が境界、Content-Transfer-Encodingなし、パートヘッダ16 KiB以下、終端の後はCRLFだけ）は画像と同じ。
- 受信：本文の上限22,349,832バイト（Content-Lengthで本文を読む前に413）。同時に受けるのは2件まで（超えると429 `intake_busy`）。無通信20秒・全体120秒で408。
- 検証：safetensors はエンジンと同じ `h3_text_rows_parse` で検査し、BF16・タグ・出力元・SHA-256 だけをメモリに残す。**一時ファイルは作らない**（本文はメモリで受けて検査後に捨てる。最大約22 MB×2件）。成功・拒否・途中切断・時間切れのどれでも受信枠は戻る。
- 受付の後：トークンの再確認と停止中・更新準備中の確認をしてから、ジョブ側（C3）へ渡す。C3 までは 501 `external_conditioning_unavailable` で、検査済みの識別値・行数・出力元を返すだけで何も実行しない。

### 試験

- `ExternalConditioningTests` 14件：識別値（タグあり・なし・格納順で同じ、1要素・行数で別）、エンジンの読み込みの拒否、C1で書き出した行の識別値がCLIと一致、パート順・境界・終端CRLFなし、境界に似た内容、未知・重複・欠落・空・型違い・型なし・超過、前置き・終端後の余り・閉じ境界なし・転送符号化・途中切れ、paramsがオブジェクトでない、HTTP経由での受付、JSONの生成は従来経路、本文前の拒否（トークン・Host・本文超過）、途中切断と時間切れ後に枠が0、同時数超過の429、2,048行の受付と2,049行の拒否。
- `swift test` 全体：309件、失敗0、スキップ24（C のコードは C1 から変えていない）。

### 実機（このブランチのアプリ、2026-12-23）

C1で書き出した35行を curl で送った。

| 送ったもの | 応答 |
|---|---|
| タグあり | 501、sha256 `27c9523d…f302b`・35行（CLIと同じ識別値） |
| タグなし・パート順逆・`application/x-safetensors` | 501、同じ識別値 |
| `negative_conditioning` を追加 | 400 `unknown_part` |
| トークンなし | 401 |
| Host `evil.example:8420` | 403 `host_not_allowed` |
| `params` が `text/plain` | 415 `unsupported_part_type` |
| JSON の `/api/validate`、`/api/status` | 従来どおり |
- アプリ側はまだ外部条件を使わない。`h3_params` が大きくなったため `make libh3.a` の後に Swift を再ビルドする必要があり、再ビルドした `swift build` と `swift test`（H3cAppTests 295件、失敗0、スキップ24）は通過した。
