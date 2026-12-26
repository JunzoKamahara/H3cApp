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
- C1 の時点ではアプリ側は外部条件を使わない。`h3_params` が大きくなったため `make libh3.a` の後に Swift を再ビルドする必要があり、再ビルドした `swift build` と `swift test`（H3cAppTests 295件、失敗0、スキップ24）は通過した。

## C2　受信（実装済み）

- 経路：`POST /api/generate` は `Content-Type` が `multipart/form-data` のときだけ大容量経路へ（`HTTPServer.StreamRoute.accepts`）。JSON は従来どおり1 MiBの経路。multipart の生成は画像アップロードと同じ厳しいHost規則を使う。
- パート：`params`（`application/json`、1 MiB以下、JSONオブジェクト）と `positive_conditioning`（`application/octet-stream` か `application/x-safetensors`、21,235,720バイト以下）を各1回。順序は自由、ファイル名は読まない。未知・重複・欠落・空・名前なしは400、パート超過413、型違い・型なし415。枠組みの規則（先頭が境界、Content-Transfer-Encodingなし、パートヘッダ16 KiB以下、終端の後はCRLFだけ）は画像と同じ。
- 受信：本文の上限22,349,832バイト（Content-Lengthで本文を読む前に413）。同時に受けるのは2件まで（超えると429 `intake_busy`）。無通信20秒・全体120秒で408。
- 検証：safetensors はエンジンと同じ `h3_text_rows_parse` で検査し、BF16・タグ・出力元・SHA-256 だけをメモリに残す。**一時ファイルは作らない**（本文はメモリで受けて検査後に捨てる。最大約22 MB×2件）。成功・拒否・途中切断・時間切れのどれでも受信枠は戻る。
- 受付の後：トークンの再確認と停止中・更新準備中の確認をしてから、ジョブ側（C3）へ渡す。C2 単独の時点では 501 `external_conditioning_unavailable` で検査結果だけを返していた（下表）。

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

## C3　ジョブ（実装済み）

- フォームを読まず、書かない。`params` から実行要求を直接組み立て、既存の実行ループ（1本だけのバッチ）で走らせる。プロンプト・参照・LoRA・詳細設定・下書きは一切触れない。
- 受け付ける `params`：`seconds`（1〜15、既定5）、`size_profile`（既定 `square`＝512×512）、`steps`（2〜40、既定20）、`seed`（省略時は乱数）、`client_request_id`（1〜128文字）、`kind`（`video` のみ）、`count`（1のみ）。速度・計算方式は JSON の生成で省略したときと同じ既定値に固定（品質優先、50層、reuse 2、標準の注意、使えれば int8 キャッシュ）。
- 拒否（400）：理由付きの `unsupported_param`（`prompt`、負条件・CFG系、参照・先頭/末尾フレーム・CodecOPSD、指定音声、続き・連結、LoRA・サンプラー、`text_encoder`、`from_form`、速度・計算方式の指定）、それ以外の未知キーは `unknown_param`、範囲外は `invalid_params`。
- 状態の確認（フォームの検査からプロンプト・入力・テキストエンコーダを除いたもの）：モデル未準備・終了中は503、生成中・キャッシュ作成中・取り込み中・拡大中・連結中・移動中・GPUの他所使用は409 `busy`、通常H3以外は409 `unsupported_model`、int8キャッシュなしは409 `attention_cache_missing`。エンジンの計画を受付時に実行し、計画できなければ400 `plan_failed`、メモリ超過は400 `too_large`。
- 重複判定：既定値を補った設定と条件の識別値（出力元・行数・BF16・タグを覆う SHA-256）を長さ付きで連結したハッシュ。同じIDで同じ内容は200 `duplicate`（同じジョブ）、内容が違えば409 `client_request_id_conflict`。照合・受付記録・開始はメインアクター上で一続きに行う。受付記録（api-jobs.json）が書けなければ500 `job_not_recorded` で実行しない。
- 記録：動画のJSONは `draft.prompt` が空、`externalConditioning`（sha256・行数・出力元・空間・版）を持つ。条件本体は保存しない。ジョブにも同じ情報（`external_conditioning`）。プロジェクトの一覧では「外部の文章条件（N行）」と表示。「設定を戻す」ではフォームの文章を残し、ほかの設定だけ戻して案内を出す。
- 完了：保存された動画のパスを生成の完了から直接ジョブへ記録し、プロジェクトのファイル差分は使わない。中止はAPI（`job_id`）でも画面の停止でも、実行中のジョブを `cancelled` にする（JSON の生成のジョブも同じになった）。
- エンジンへは `H3GenerationParams.externalText` で渡し、行のポインタは C 呼び出しの間だけ有効。走行中に保持するのは実行中の1件分の行だけ。
- C1 の修正：空の参照配列でもアドレスを持つ呼び出し側（Swift）があるため、参照の有無は件数だけで判定するようにした（実機で計画が通らなかった原因）。計画に失敗したときは理由をログに出す。

### 試験

- `ExternalGenerateJobTests` 7件：既定値と指定値、JSON生成のキーの拒否理由、範囲外、重複判定（既定値の明示・省略、タグ省略で同じ、seed・設定・条件で別、IDは含まない）、動画記録とジョブ記録の往復と旧記録の読込、記録が書けないときジョブを残さない、拒否された依頼でフォーム・LoRA・ジョブ記録が不変、「設定を戻す」で文章を残す。
- `make test` 通過（外部行の試験は176件）。

### 実機（M5・24GB、このブランチのアプリ、2026-12-23）

テスト用プロジェクトを新規作成し、通常 H3（GGUF）、`landscape-medium`・2秒（56フレーム）・8ステップで実行。終了後は元のプロジェクトを開き直した。

| 手順 | 結果 |
|---|---|
| JSON の生成（プロンプト、seed 1919） | 完了 84.4秒 |
| 外部条件（C1 の35行、プロンプトなし、seed 1919） | 202 → 完了 74.4秒。映像・音声潜在がJSONの生成とバイト一致、MP4は672×384・56フレーム・音声2.33秒 |
| 実行中に同じ依頼 | 200 `duplicate`、同じ job_id |
| 同じIDで seed だけ変更 | 409 `client_request_id_conflict` |
| 実行中に別ID | 409 `busy` |
| `prompt` 付き | 400 `unsupported_param` |
| 終了後に同じ依頼 | 200 `duplicate`、`completed` |
| 同じ条件で seed 1920 | 完了 78.4秒。条件キャッシュがヒット |
| 別の依頼を12秒後に `job_id` で中止 | `cancelled`、出力なし |
| 前後のフォーム（`/api/status`）とプロジェクトの下書き | 変化なし |

- エンジンのログ：外部条件の1本目は条件キャッシュのキーが違うため「miss」だが、精錬済み文章のキャッシュ（内容で照合）は JSON の生成のものに「hit」。2本目以降は両方「hit」。

### 未確認

- 画面の停止ボタンでの中止 → C5 で確認済み。
- プロジェクトを開いていないときの出力（一時フォルダの動画。次の生成で置き換わる）。
- ComfyUI が実際に作った条件、ComfyUI との同居時のメモリ（C5・C6）。

## C5　機能通知・ComfyUIノード・文書（実装済み、ComfyUI本体での結合は下の「Mac Studio での結合」）

- `GET /api/capabilities` に `external_conditioning` を追加（`api_version` は4のまま）：`available`（通常H3のとき true）、`model_families`、パート名・型・上限、safetensors の形式（メタデータ4項目の許可値、`embedding` BF16 `[rows, 5120]`、任意の `tags` U8 全1、1〜2,048行）、本文上限・同時数・時間制限、`negative`・`cfg`・`loras`・`validate` は false、`params`（各値の範囲と既定値。`kind` は `video`、`count` は1、`size_profile` は `<形>-<大きさ>[-x2]` の18種、旧名と `custom-WxH` も可）、`refused_params`、結果の取り方、記録する項目（行そのものは保存しない）。
- `kind` は C3 から `video` だけを受け、他は400 `invalid_params`（`count` は1のみ）。capabilities にも同じ値を出す。
- ComfyUIノード：`tools/comfyui/ComfyUI-H3cApp-Jobs/`（`__init__.py`・`nodes.py`・`h3capp_client.py`・README英日・LICENSE・pyproject.toml）。ノードは1つ「H3cApp Video from Conditioning (MiniMax H3)」。標準ライブラリのみ（torch は ComfyUI のテンソルを BF16 に丸めるときだけ使う）。
  - CONDITIONING の検査：1件・バッチ1・`[1, 行数, 5120]`・1〜2,048行、`minimax_token_tags` が全1（無ければ MiniMax H3 のエンコーダ由来でないとして拒否）、`pooled_output` は None、行を隠す attention mask・範囲・時間区間・強さ・フック・参照などのキーは名前付きで拒否。削って合わせることはしない。
  - float32 を BF16（最近接偶数丸め）にして safetensors を作り、capabilities で形式・モデル・行数・設定の範囲を確かめてから `POST /api/generate` を1回送る。返った識別値（sha256）が送った行のものと違えばジョブを中止して失敗にする（識別値の計算はエンジンの `h3_text_rows_digest` と同じ）。
  - `GET /api/jobs/{id}` を追い、`completed` で `result`（プロジェクト内のMP4のパス）と job_id を返す。ComfyUI の中断・タイムアウトでは `POST /api/cancel` を送る。トークンは空ならこのMacのH3cAppのものを読む。
  - 配布：`tools/comfyui/make_zip.sh` が `build/comfyui/ComfyUI-H3cApp-Jobs-0.1.1.zip` を作る（中身はこの1フォルダだけ、キャッシュ除外）。
- 設計文書にある「既存3ノード」（MacCheck版）はリポジトリ・このMac・Dropboxのどこにも見つからなかったため、このノード1つだけで始めた。
- `docs/API.md`・`API.ja.md` に「外部で作った文章条件（ComfyUI）」の節。`skills/h3capp` に `generate-conditioning FILE` を追加（capabilities に項目がなければ送らない）。

### 試験

- ノード：`python3 -I -m unittest discover -s tools/comfyui/tests` 15件（CONDITIONING の受理と拒否9種、BF16 丸め、safetensors の配置、C1 の35行で識別値とファイルが一致・float32 経由で値が変わらない、multipart、偽サーバーでの送信1回・大きいseedは文字列・送る前の拒否4種・失敗ジョブ・識別値不一致で中止・中断で中止・トークン違い・接続不可）。
- `ExternalGenerateJobTests` に capabilities の試験（params の一覧が受理するキーと一致、拒否一覧が理由付き拒否と一致、サイズ名がすべて解釈できる、上限値が受信側と同じ）。`ExternalConditioningTests` に160行（1.6 MB、JSONの1 MiB超え）の受信を追加（2,048行・約21 MBの受信は C2 から）。
- skill：`test_h3capp_skill.py` に2パートの送信と、項目のない版には送らない試験。32件通過。
- `swift test` 全体：317件、失敗0、スキップ24（C のコードは C3 から変えていない）。

### 実機（M5・24GB、このブランチのアプリ、2026-12-23）

ComfyUI と PyTorch はこのMacにないため、ノードを ComfyUI と同じ方法（フォルダをパッケージとして読み込む）で読み込み、内蔵32Bが長いプロンプトから作った149行（1,526,221バイト）を ComfyUI の CONDITIONING と同じ形（float32 `[1, 149, 5120]`、`{"pooled_output": None, "minimax_token_tags": [1]*149}`）で渡した。テスト用プロジェクトを新規作成し、終了後に元のプロジェクトを開き直した。`landscape-medium`・2秒・8ステップ。

| 手順 | 結果 |
|---|---|
| JSONの生成（同じプロンプト、seed 2025） | 完了 86.3秒 |
| ノード（149行、seed 2025） | 完了 78.8秒、MP4 はプロジェクト内にあり、672×384・56フレーム・音声2.33秒。映像・音声潜在がJSONの生成とバイト一致。ジョブの sha256 はノードの計算と一致 |
| ノード実行中に画面の停止ボタン | ジョブは `cancelled`（`cancel_requested` true、出力なし）、ノードは `[cancelled]` で失敗として終了 |
| 2,048行（20,974,289バイト）の本文を7件（うち2件同時）受信 | 行の検査後に400 `unsupported_param`。アプリの常駐メモリは初回に +121 MiB（2件同時の時点）、その後は同じ操作で +20 MiB の上下のみで増え続けない |

- 初回の実行で、capabilities の `size_profile` が旧名（`landscapeNative` など）を並べていたため、ノードの事前確認が `landscape-medium` を拒否した。アプリ自体はどちらも受けるので、capabilities を `<形>-<大きさ>[-x2]` の一覧に直した。
- エンジンのログ：「text rows given by the caller (149 rows, …); no text encoder」。

### 未確認

- ComfyUI 本体が作った CONDITIONING（実際の `minimax_token_tags`・dtype・層の選び方、torch テンソルからの BF16 化）と、ComfyUI の UI でのノードの表示・中断。
- ComfyUI との同居時のメモリ（M5 24GB）、Mac Studio 128GB での結合（C6）。
- C4（キャッシュ照会・解放）→ 下の C4 で実装済み。

## C4　キャッシュの照会・解放（実装済み）

- `H3Engine`：エンジンの直列キュー上で `h3_cache_get_info` を読み、取得時刻付きの `H3CacheInfo` として保持する。読むのは各生成の終わりと、照会・解放のとき。解放（`h3_cache_clear`）も同じキュー上で行う。依頼済みで終わっていない生成を数えておき、解放の番が来たときに1件でもあれば何も解放しない（受付時の確認の後に依頼された生成を守る再確認）。
- `GET /api/cache`：会話条件（件数・バイト数）、精錬済み文章、AdaLN のバイト数、準備済みDiT・動画デコーダの有無（大きさは数えない）、数えたバイトの合計、`taken_at`、`fresh`、`generating`。生成中はキューに触れず、前の生成の終わりに読んだ値を `fresh: false` で返す。GPUの使用量とは別物だと応答とcapabilitiesに書く。
- `POST /api/cache/clear`：生成・バッチ・int8キャッシュ作成中は409 `busy`。何も動いていなければキュー上で解放し、前後の値と `freed_counted_bytes` を返す。キューの番に来る前に生成が依頼されていたら409（何も解放しない）。他の作業でキューが10秒より長くふさがっていれば202 `queued`。モデル・LoRA・アップロード・int8キャッシュのファイルは対象外。
- API の要求処理は非同期なので、キューの完了をメインスレッドを止めずに待つ。
- capabilities の `endpoints` に2つを追加し、`cache` に対象と性質を書いた。`docs/API(.ja).md` に節を追加し、skill の SKILL.md から案内した。

### 試験

- `EngineCacheAPITests` 4件：モデルなしでは両方とも503 `engine_not_ready`（経路からも）、値の項目ごとの返し方（取得時刻、数えないものは null）、capabilities。
- `swift test` 全体：321件、失敗0、スキップ24（C のコードは変えていない）。

### 実機（M5・24GB、このブランチのアプリ、2026-12-23）

テスト用プロジェクトを新規作成し、プロンプトの生成（`landscape-medium`・2秒・8ステップ・seed 1919）で確かめた。終了後は元のプロジェクトを開き直した。

| 時点 | 結果 |
|---|---|
| 起動直後 | 200、すべて0、`fresh: true` |
| 生成中の照会 | 200、`fresh: false`・`generating: true`、起動直後に読んだ値 |
| 生成中の解放 | 409 `busy` |
| 生成後の照会 | 会話条件1件 358,435バイト、精錬済み文章 734,720バイト、AdaLN 0、DiT・デコーダは保持なし。`taken_at` はジョブの終了から約2秒後 |
| 解放 | 200、`freed_counted_bytes` 1,093,155、解放後はすべて0 |
| 解放後に同じ生成 | 条件・精錬済み文章ともキャッシュ「miss」で作り直し、88.6秒。映像・音声潜在が1回目とバイト一致 |
| 解放せずにもう一度 | 両方「hit」、80.6秒。潜在は1回目とバイト一致 |

- このアプリが生成の間に保持するのは会話条件と精錬済み文章（バッチ中はAdaLNも）だけで、準備済みDiTとデコーダは保持しない設定のため、解放で減るのは約1 MBだった。

### 未確認

- バッチの途中での解放（受付時に409になる経路のみ確認）。
- 受付の確認と解放の実行のあいだに生成が依頼される場合（再確認の経路）は、実機では起こしていない。
- AdaLN を保持しているバッチ直後や、外部の行（2,048行など大きいもの）の後の値。

## Mac Studio での ComfyUI 結合（2026-12-23）

Mac Studio（M4 Max・128 GB・macOS 26.6.2）の Claude Code セッションが、NAS のキットの手順で実施した。ComfyUI v0.49.0（commit 81ede54、torch 2.16.0、Python 3.15.3、mps）を新しく用意し、ノードは ZIP から `custom_nodes` に展開、H3cApp はキットのブランチ版（C5 時点、通常 H3「MiniMax-H3 GGUF」、LoRA なし）。テキストエンコーダは ComfyUI 公式の `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`（15.7 GB）で、NVFP4 のまま読めたが、ComfyUI は CPU・fp16 に展開して動かした。テスト用プロジェクトで生成し、終了後に元のプロジェクトを開き直した。`landscape-medium`・2秒・8ステップ。

| 手順 | 結果 |
|---|---|
| 短いプロンプト（cat、seed 1919、初回） | 成功 110.3秒（うち H3cApp のジョブ 98秒、エンコーダ読み込みとエンコード約12秒）。35行。MP4 は HEVC 672×384・56フレーム＋AAC 2.33秒 |
| 同じ文で seed 1920 | 成功 98.3秒。ComfyUI はエンコード結果を再利用し、H3cApp は条件キャッシュがヒット |
| 長いプロンプト（village、seed 2025） | 成功 110.3秒。149行・1,526,221バイトの送信 |
| 40秒で ComfyUI を中断 | ノードは `execution_interrupted`、H3cApp のジョブは `cancelled`（`cancel_requested` true、出力なし） |
| 送受信の識別値 | ComfyUI が送ったファイル（`H3CAPP_SAVE_CONDITIONING`）から計算した sha256 と、H3cApp のジョブの `external_conditioning.sha256` が4回とも一致（M5 で再計算しても一致）。タグはすべて1、メタデータは `qwen3-vl-32b-l50-pre-final-norm` |
| ComfyUI の行と H3cApp の32B（GGUF、M5）の行 | 行数は 35/35・149/149 で一致。トークンIDも H3cApp のトークナイザ（`h3_tokenizer_encode`、M5 と同じ tokenizer.json・tokenizer_config.json）と全位置で一致。cosine は cat 平均 0.99518・最小 0.98920、village 平均 0.99353・最小 0.67043。値のバイト一致はなし |
| メモリ（2秒ごと） | 空きの最小 87 %、スワップ 3,048.88 MiB で試験前から変化なし。常駐の最大は H3cApp 11,415 MiB、ComfyUI 17,246 MiB（エンコーダ読み込み後ほぼ 15.5 GB で一定） |

- village で cosine が 0.99 未満の3行（行20 `' kn'` 0.670、行33 `' w'` 0.880、行122 `' c'` 0.931）は、どれも2トークンに分かれた単語の先頭の短いかけら。次のかけらの行は約0.997で、ずれはその1行だけ。トークンIDは両者で同じなので、エンコーダの量子化・計算精度の違い（NVFP4 を CPU・fp16、GGUF）によるもの。
- 映像は両プロンプトとも内容に合っていた（Mac Studio 側の目視、0・28・55フレーム）。音声は数値のみ（cat 平均 −45.5 dB、village 平均 −43.0 dB）で、耳では聞いていない。
- ComfyUI の torch テンソルから BF16 にする経路（M5 では未確認だったもの）は、識別値の一致で確認できた。

### 未確認

- M5 24GB での ComfyUI との同居（Mac Studio の常駐量の合計は約28 GB）。
- ComfyUI の画面からの実行（今回は API 用ワークフローと `comfy_run.py`）→ 下の C6 で実施。
- ComfyUI の行とH3cApp自身の行での画質の比較（行が一致しないため潜在の比較はしていない）。

## C6　実機受け入れ（2026-12-23）

設計 v2 の受け入れ6項目。M5（24GB）は新しいテスト用プロジェクトで、終了後に元のプロジェクトを開き直した。設定はすべて `landscape-medium`・2秒・8ステップ。行は Mac Studio の ComfyUI が送ったもの（cat 35行・village 149行）と、M5 の内蔵32Bの行（cat 35行）。

| 項目 | 結果 |
|---|---|
| 1 既存の経路 | JSON の生成（cat、seed 1919）完了。画像をアップロードして先頭フレームにした生成（`/api/validate` 200 → 完了、記録の `firstFrame` はプロジェクトに写した画像）。「既存3ノード」のComfyUIワークフローは見つからないため対象なし（C5） |
| 2 潜在の一致 | M5 の32Bの行（別ID）が同じ seed の JSON の生成と映像・音声潜在でバイト一致（C1・C3・C5 に加えて4度目）。ComfyUI の行は送信前後の識別値が一致して完走（Mac Studio）。M5 で ComfyUI の行から作った潜在は、32Bの行からのものと全要素で異なる（エンコーダの量子化の違い。画質比較は未実施） |
| 3 32Bなしのモデル | アプリに `text_encoder` フォルダのないモデル（`tokenizer.json`・`tokenizer_config.json` は空、ほかは本物へのリンク、int8 キャッシュは既存へのリンク）を登録・選択。capabilities `available: true`、受付・計画・生成とも成功し、映像・音声潜在が完全なモデルでの JSON の生成とバイト一致。ログは「no text encoder」。フォーム（LoRA を含む）は前後で同じ。終了後にモデルを戻し、登録とリンクを外した（本物のモデルと int8 キャッシュは不変） |
| 4 重複・取り違え | 同じ依頼を同時に2本：202 と 200 `duplicate`（同じ job_id、0.034秒）。全文を送って応答を読まずに切断→同じIDで再送：200 `duplicate`、そのIDのジョブは1件。別IDで条件を ComfyUI cat → village → 32B の cat と替えると、それぞれ条件キャッシュが miss で、32Bの cat は JSON の生成とバイト一致（先の条件を使っていない） |
| 5 一時ファイル・停止後 | 本文の途中切断、行の拒否（`invalid_conditioning`）、設定の拒否（`unsupported_param`）、APIの中止、画面の停止ボタン、生成中の終了（確認画面で「中断して終了」）→再起動のいずれの後も、受信由来の一時ファイルはなし（増えたのは api-jobs.json と Metal のキャッシュだけ）。生成中に終了したジョブは再起動後 `interrupted`。停止・中止・再起動の後の新しい依頼はどれも完了。**生成中の終了では一時フォルダに潜在（`H3cApp_<時刻>_1.h3lt`）が残り、次の起動でも消えなかった**（下の修正） |
| 6 M5 と Mac Studio | 下表 |

### 修正

- 起動時の一時ファイルの掃除が動画（`.mp4`）だけで、生成中に終了したときに隣に書かれた潜在（`.h3lt`）が残っていた（Issue #19 以前からの動作）。潜在も消すようにし、掃除はウィンドウを開くたびではなく起動ごとに1回にした（後から開いたウィンドウが、別のウィンドウで走っている生成のファイルを消さないため）。同名の潜在を置いて起動すると消えることを実機で確認。`StaleTempFileTests`。
- `GET /api/jobs/{id}` に、実行中のジョブだけ `progress`（`fraction` 0〜1＝画面の進捗バー、`stage`、`detail`、`elapsed_seconds`、`remaining_seconds`）を追加。実機で 0 → 0.95 まで単調に増え、完了後の応答には出ない。
- ComfyUI ノード（Mac Studio の画面試験で分かったこと）：
  - 進捗バーが 1/8 のまま→ ジョブの `progress` に合わせて 0〜100 で進める（古い応答では従来どおり開始と完了だけ）。
  - `video_path` がノード上に出ない（ComfyUI は独自の `ui.text` を表示しない）→ 例のワークフローに ComfyUI 標準の「Preview as Text」（`PreviewAny`）をつなぎ、README に書いた。
  - H3cApp を終了した状態でトークン欄が空だと「トークンがない」と出た→ トークンファイルがないときは H3cApp が応答するかを先に確かめ、応答しなければ「起動していない」と出す。
  - トークン欄に値があると ComfyUI が「ネットワークエラー」と分類した（文言の「Connection refused」「urlopen」による）→ それらを含まない文言にした。401 は「api_token を空にするか、全体設定 > API のトークンを」と短くした。
  - ツールチップのない入力（seconds・size_profile・steps・seed・server_url・timeout_seconds）に説明を付けた。
  - ノードの試験は19件（到達不能時の文言、トークンファイルなしの2通り、401 の文言、進捗）。

### M5 と Mac Studio（同じ条件、ComfyUI が作った行）

| | M5 24GB（int8 キャッシュ） | Mac Studio M4 Max 128GB（SSDストリーミング） |
|---|---|---|
| ComfyUI のエンコード | —（M5 に ComfyUI なし） | 約11〜12秒（CPU・fp16、初回はエンコーダ読み込み込み） |
| 受付（転送・検査・計画、35行 358 KB） | 0.009〜0.034秒 | 未計測 |
| H3cApp のテキスト処理 | 0.3〜0.6秒（準備中の全体） | 0.3秒（準備中の全体） |
| ノイズ除去（8ステップ） | 49.8〜51.4秒 | 73.4〜75.7秒 |
| 映像・音声への変換 | 26.5〜26.9秒 | 22.3〜27.3秒 |
| ジョブ全体 | 約78秒 | 96〜101秒 |
| メモリ | 空き最小 44〜45 %、スワップ 3.57 GB で試験中の増加 16 MiB 以内 | 空き最小 87 %、スワップ増加なし（H3cApp 11.4 GB・ComfyUI 17.3 GB） |

- Mac Studio の M4 Max はテンソル用のハードウェアがないため int8 キャッシュを使わず SSD ストリーミングで動く（記録の `computeMode`）。差はノイズ除去（1ステップ約9.2〜9.5秒、M5 は約6.3秒）で、変換はほぼ同じ。
- 段階別の時間は `/api/status` の段階を0.25秒ごとに記録する `tools/issue19/stage_timer.py` で、両方とも ComfyUI が作った行（cat 35行の seed 1919・1920、village 149行）。Mac Studio は修正後のキット2で計測（1回目の前にキャッシュを解放し、条件キャッシュは miss・hit・miss）。

### Mac Studio での ComfyUI の画面からの実行（キットのブランチ版、修正前のノード 0.1.0）

| 手順 | 結果 |
|---|---|
| ノードの追加 | 右クリック＞ノードを追加＞H3cApp に表示。入力・既定値・size_profile 18種・出力2つ。ツールチップは conditioning・api_token・ノードの説明のみ（→修正） |
| ワークフロー（UI用JSON）を「開く」 | 3ノード・2リンク、欠けたノードなし |
| 実行 | 緑枠が CLIPTextEncode → H3cApp のノードへ。107.08秒で完了（ジョブ97秒）、MP4 あり。進捗バーは13 %のまま、`video_path` はノード上に出ず history とメディアアセットのビューアにだけある（→修正） |
| seed 固定で再実行 | 0.00秒、ジョブなし（ComfyUI のキャッシュ）。randomize は送った後に seed を変えるため1回目はキャッシュ、2回目で新しいジョブ（96.63秒） |
| 画面から中止（約10秒後） | ComfyUI は中断、H3cApp のジョブは `cancelled`・出力なし。その後の実行は成功（96.56秒） |
| トークン誤り | 赤枠とエラー表示。本文は「GET /api/capabilities gave 401: missing or wrong API token …」（ComfyUI のエラー報告では一部が伏せ字）（→文言を修正） |
| H3cApp を終了した状態 | トークン欄が空：「no API token …」、値あり：ComfyUI が「ネットワークエラー」と表示（→修正） |
| 長いプロンプト（village、149行） | 成功 111.61秒（ジョブ100秒） |
| メモリ | 空き最小 87 %、スワップ増加なし |

- 報告書には「M3 Ultra」とあるが、動画の記録の `deviceLine` は「Apple M4 Max」（前回と同じ機械）。

### Mac Studio での修正後のノード 0.1.1（キット2、7ac853b のアプリ）

| 手順 | 結果 |
|---|---|
| UI用ワークフローを開く | 4ノード（Preview as Text を含む）・3リンク、欠けたノードなし |
| 実行（cat、seed 1919） | 進捗バーが 1 → 18 → 29 → 39 → 49 → 68 → 77 → 88 → 95 % と進んで完了。Preview as Text に MP4 のパス。106.74秒（ジョブ97秒） |
| ツールチップ | 6つの入力すべてに表示 |
| トークン誤り | 「H3cApp did not accept the API token (401). Leave api_token empty …」。エラー報告でも伏せ字なしで読める |
| H3cApp を終了（トークン欄が空・値あり） | どちらも「H3cApp is not running at … or its local API is off …」。値ありでも「ネットワークエラー」にならない（エラー報告では URL だけ伏せ字） |
| 中止（約10秒後） | ジョブは `cancelled`・出力なし。その後の実行は完了し、Preview as Text が新しいパスに変わる |
| メモリ | 空き最小 87 %、スワップ増加なし（H3cApp 11.4 GB・ComfyUI 17.3 GB） |

- 後の実行がエラーで終わっても、Preview as Text には前に成功した実行のパスが残る（ComfyUI の表示の仕組み。エラーはノードの赤枠とトーストで分かる）。
- 機械は Mac16,9・Apple M4 Max（記録の `deviceLine` と system_profiler）。前回までの報告書の「M3 Ultra」は誤りと Mac Studio 側が訂正した。

### 未確認

- M5 24GB での ComfyUI との同居（M5 に ComfyUI がない）。
- 生成の途中で失敗した場合（失敗を起こす手段がない）、更新（Sparkle）での再起動。
- ComfyUI の行と内蔵32Bの行での画質の比較。


## ほかの機械からの利用：ジョブの結果の受け取り（2026-12-23）

- `GET /api/jobs/{id}/result`：ジョブの結果ファイル（MP4、画像なら PNG）を返す。ファイルは応答を作るときに開き、1 MiB ずつ送る（全体をメモリに読まない）。完了前は `409` `job_not_completed`、結果なしは `404` `no_result`、ファイルが移動・削除・置き換えられたら `410` `result_gone`。`Content-Length` と `Content-Disposition` 付き。capabilities の `endpoints` と `external_conditioning.result.file` に載る。
- ノード 0.2.0：入力 `copy_video`（`auto`・`yes`・`no`、既定 `auto`）。`auto` は `server_url` がこの機械（127.0.0.1・localhost・::1）でなければ、MP4 を ComfyUI の `output/H3cApp` に `.part` で受けて名前を変え（同名は置き換えない）、そのパスを返して動画として表示する。SSH トンネルでは `server_url` が 127.0.0.1 になるので `yes` を使う。トークンファイルがなく、ほかの機械を指しているときは `api_token` か `H3CAPP_TOKEN` を求める `no_token` になる。
- 試験：Swift 324（失敗 0、スキップ 24）、ノード 25（ResourceWarning なし）。

### 実機（M5・24GB、このブランチのアプリ、試験プロジェクト）

| 確認 | 結果 |
|---|---|
| ノード（`copy_video=yes`、ComfyUI の行 35 行・2 秒） | `output/H3cApp/20261223-201413_seed1919.mp4` に保存。プロジェクトの MP4 とバイト一致（725,258 バイト） |
| `GET /api/jobs/{id}/result` | 200、`video/mp4`、`Content-Length` 725,258、ファイル名付き、プロジェクトの MP4 と同じ SHA-256 |
| 実行中・中止したジョブ | どちらも 409 `job_not_completed` |
| ないジョブ | 404 `no_job` |
| MP4 を移動 → 戻す | 410 `result_gone` → 200 |
| ダウンロード中の中断 | 保存先に `.part` も残らない |

### SSH トンネル経由（M5 の中、自分の権限で動かした一時的な sshd・制限付きの鍵）

| 確認 | 結果 |
|---|---|
| 手元のポートを変えたトンネル（18420 → 8420） | 生成が 403 `host_not_allowed`（アップロードの Host の規則がポート 8420 を求める）。ノードのエラーと README にトンネルのポートを 8420 のままにするよう書いた |
| 同じポートのトンネル（`[::1]:8420` → 127.0.0.1:8420） | 生成できた。`copy_video=auto` は M5 上のパス、`yes` はダウンロードしてプロジェクトの MP4 とバイト一致（約 78 秒） |
| 鍵の制限（`command="cat …api-token"`・`restrict,port-forwarding,permitopen="127.0.0.1:8420"`） | SSH で受け取ったトークンがファイルと一致。ほかのコマンドもトークンを出すだけ、8420 以外への転送と端末は拒否 |

### 別の機械どうしの SSH トンネル（キット 4、2026-12-24）

M5（クライアント、ノードの `h3capp_client`）→ SSH トンネル → Mac Studio（M4 Max・128 GB）の H3cApp（b404865 のアプリ）。Mac Studio の `authorized_keys` に上と同じ制限付きの鍵。M5 は VPN 経由で、`.local` の名前は通らず IP で接続。生成は landscape-medium・8 steps。

| 確認 | 結果 |
|---|---|
| SSH でトークンを受け取る | 64 文字。ほかのコマンドも同じトークンを出すだけ |
| 22 番への転送 | `administratively prohibited` で拒否 |
| トンネル越しの capabilities | API v4、`external_conditioning.result.file` あり |
| `copy_video=yes`（35 行・2 秒） | M5 にダウンロード、3,472,481 バイト。Mac Studio のプロジェクトの MP4 と同じ SHA-256（98 秒） |
| `copy_video=auto`（35 行・2 秒） | ダウンロードせず、Mac Studio 上のパスを返す（96 秒） |
| `copy_video=yes`（149 行・5 秒） | M5 にダウンロード、8,237,492 バイト。プロジェクトの MP4 と同じ SHA-256（245 秒）。HEVC 672×384・AAC |
| 25 秒で中止 | `cancelled`、MP4 は増えない |
| トンネルを閉じた後 | `unreachable`「H3cApp is not running at http://127.0.0.1:8420 …」 |

### Mac Studio の ComfyUI の画面（ノード 0.2.0、キット 4）

| 確認 | 結果 |
|---|---|
| `copy_video` のツールチップ | 表示される |
| `copy_video=yes` | ノードの下に動画が出て再生できる（672×384・2.33 秒）。Preview as Text は `ComfyUI/output/H3cApp/…mp4`。プロジェクトの MP4 と同じ SHA-256。AAC 2 ch 32 kHz の音声トラックあり（音は聞いていない） |
| `copy_video=auto`（同じ機械） | ダウンロードせず、プロジェクトの MP4 のパス。ノードの出力に動画なし。ただし同じページで `yes` の直後に実行すると、前回の動画プレーヤーが画面に残る（ノードの出力は text だけ。ComfyUI のフロントエンド側の表示の残り）。ページを読み込み直すと出ない |

- 同じ seed・設定の MP4 は大きさが同じで SHA-256 は毎回違う（C1 の「MP4 全体のバイト一致は求めない」のとおり）。
- H3cApp を SIGTERM で終了すると `api-token` のファイルが残る（次の起動で作り直される）。

### 直したこと（キット 4 の後）

- ノード 0.2.1：同じページで `yes` の後に `auto` や `no` を実行すると前の動画プレーヤーが残っていたのは、ComfyUI のフロントエンド（1.61.21）が、動画を含まない出力では前の動画の部品（`video-preview`）を外さないため（`useNodePreview` の `showPreview` は URL がないと何もしない）。ノードの出力だけでは消せないので、`js/h3capp_video_preview.js`（`WEB_DIRECTORY`）を加え、このノードの `onExecuted` で動画のない出力なら前のプレーヤーを外す。試験：ノード 28（Node.js で拡張の動きを確かめる 1 件、`WEB_DIRECTORY` 1 件を追加）。
- アプリ：SIGTERM（`kill`・`pkill`・launchd）で終了すると `api-token` が残っていた。SIGTERM をメニューの終了と同じ経路（`NSApp.terminate`、プロジェクトの保存、トークンファイルの削除）に通し、作業中でも確認なしで終わる。試験：Swift 325（失敗 0、スキップ 24。`testSIGTERMQuitsWithoutAsking` を追加）。

| 実機（M5、このブランチのアプリ、試験プロジェクト） | 結果 |
|---|---|
| 生成中（外部の行 35 行・2 秒、走り始めて 15 秒）に SIGTERM | 0.1 秒で終了、確認の画面なし、`api-token` なし。次の起動で試験プロジェクトが開く |
| 待機中に SIGTERM | 0.1 秒で終了、`api-token` なし |
| メニューの終了（AppleScript の quit） | 終了、`api-token` なし（従来どおり） |


### Mac Studio の ComfyUI の画面（ノード 0.2.1、キット 5、2026-12-25）

ComfyUI 0.49.0（フロントエンド 1.61.21、`--listen 0.0.0.0 --port 8188`）、アプリ b404865、試験プロジェクト。2 秒・8 steps。ページを再読み込みせずに続けて実行。`h3capp_video_preview.js` は 200 で読まれ、拡張 `H3cApp.Jobs.VideoPreview` が登録される。コンソールにこのスクリプトのエラーなし。

| 順 | `copy_video`・シード | 時間 | ノードの下 |
|---|---|---|---|
| 1 | yes・1919 | 106.2 秒 | 動画が出て再生できる |
| 2 | auto・1920 | 96.7 秒 | 前のプレーヤーが消える（video 要素なし）。Preview as Text は H3cApp 側のパス |
| 3 | yes・1921 | 96.8 秒 | 新しい動画が出て再生できる |
| 4 | no・1922 | 97.7 秒 | プレーヤーは残らない |

- yes の 2 本は `output/H3cApp` のファイルとプロジェクトのファイルで SHA-256 が一致。
- プレーヤーが消えたあともノードの高さは前のまま（約 479）で、下に空きが残る。ノード 0.2.2 で、プレーヤーを外したときに残りの中身の高さ（`computeSize`）まで縮める（幅はそのまま。プレーヤーのない実行では利用者が変えた高さを変えない）。試験：ノード 28（拡張の試験の確認を 8 項目から 13 項目に）。

### Mac Studio の ComfyUI の画面（ノード 0.2.2、キット 6、2026-12-25）

キット 5 と同じ条件。ページを再読み込みせずに続けて実行し、`node.size`（幅×高さ）を記録。スクリプトは `computeSize` を含む版が 200 で読まれ、コンソールにこのスクリプトのエラーなし。

| 順 | `copy_video`・シード | 時間 | ノードの下 | 幅×高さ |
|---|---|---|---|---|
| 実行前 | | | | 380×280 |
| 1 | yes・2001 | 107.2 秒 | 動画が出て再生できる | 380×479.1 |
| 2 | auto・2002 | 96.6 秒 | プレーヤーが消える | 380×270（`computeSize` と同じ、空きなし） |
| 3 | yes・2003 | 96.6 秒 | 新しい動画が出て再生できる | 380×479.1 |
| 4 | no・2004 | 96.6 秒 | プレーヤーなし | 380×270 |
| 手で高くする | | | | 380×420.6 |
| 5 | no・2005 | 96.6 秒 | プレーヤーなし | 380×420.6（変わらない） |

- 読み込んだ直後の 280 は、ワークフローに保存された高さ（`computeSize` より 10 大きい）。
- 終了はメニューから、`api-token` は消える。
- 終了はメニューから、`api-token` は消える。


## CoZooo さんのノード ComfyUI-H3cApp（キット 7、2026-12-25）

Issue #19 の返事で紹介された別のカスタムノード（https://github.com/CoZooo/ComfyUI-H3cApp 、コミット 3cb13ce・版 0.1.3。既存の HTTP API を呼び、プロンプトは文字列のまま送る。ノード 19 個）を Mac Studio の ComfyUI 0.49.0 とこのブランチのアプリ（b404865、`compatible=True`・API v4・0.14.5）で動かした。例はどれも 2 秒・8 steps・`landscape-medium`（08 は `square-small`、06 は例のまま `square-small`）に下げた。音声はどれも AAC 2 ch・32 kHz。

| 項目 | 結果 |
|---|---|
| 単体試験（偽の H3cApp） | 28 件 OK |
| Server Info・Catalog・動的なプルダウン | 合格 |
| 01 文章から | 104.5 秒 |
| 02 画像を先頭フレームに | 115.2 秒 |
| 08 2 回の呼び出しと続き | 76.0 秒。2 本目の `continued_from` は取り込んだ 1 本目 |
| 05 画像・動画の参照 | 110.6 秒 |
| 途中の中断 | ジョブは `cancelled`、次の実行は 98.9 秒で成功 |
| 06 生成と拡大（`standard` ×2） | 32.1 秒、256→512 |
| 10 RefMod を作って参照 | 例のままでは失敗（下）。`latent_frames` 4・参照の強さ 0.99 で 106.5 秒 |
| ノード 0.2.2 との同居 | `auto` で 112.9 秒 |
| 04（Pika-H3-Flex）・07（画像モデル） | この Mac に該当するものがなく実施せず |

- 例 10 の素材は 6 フレームで、`latent_frames` 16（18 フレーム）は H3cApp が断る。
- **H3cApp の不具合**：`reference_paths` の RefMod の `strength` が JSON の `1`・`1.0` のとき 400（`"strength" must be a number above 0 and at most 1`）。`parseReferenceEntries` の `!(raw is Bool)` が、0 と 1 の NSNumber を Bool とみなすため（RefMod 導入時から、main にもある）。ほかの箇所は `CFBooleanGetTypeID` で判定している。CoZooo さんのノードは強さ 1.0 を既定で送り、`/api/validate` の `problems` だけを表示するため、画面には「H3cApp rejected the request.」とだけ出る。
- CoZooo さんのノードは、ワークフローの `base_url` と `token_file` を制限なく使い、そのファイルの中身を Bearer トークンとしてその URL に送る（試験中は ComfyUI を 127.0.0.1 だけで動かした）。

### 直したこと（キット 7 の後）

- アプリ：RefMod の `strength` の判定を `CFBooleanGetTypeID` に（`1`・`1.0` を受け付ける）。`ReferenceStrengthTests` 3 件：1・1.0・0.999・0.5・0.01 を受け、0・-0.5・1.0001・2・true・false・`"1"` を断り、null は既定の 1。直す前の判定では 1 と 1.0 で失敗する。Swift 328（失敗 0、スキップ 24）。
- ノード 0.2.3：このMacのトークンファイルは `server_url` がこのMac（`127.0.0.1`・`localhost`・`::1`）のときだけ読む。ほかのアドレスでは `api_token` か `H3CAPP_TOKEN` が要る。試験：ノード 29（ほかのアドレスへトークンが送られないことを偽の H3cApp で確かめる 1 件。直す前のノードでは失敗する）。

### 未確認

- Linux の ComfyUI からの接続。ComfyUI の画面からトンネル越しにほかの機械の H3cApp を使う試験（キット 3、M5 に Mac Studio から届く経路がなく実施せず）。H3cApp の「ほかの機器からの接続」をオンにした LAN 直結の試験。

## CoZooo さんのノード ComfyUI-H3cApp を今のアプリで（2026-12-26、M5）

comfy.icu に載った同じノード集（https://github.com/CoZooo/ComfyUI-H3cApp 、最新はキット 7 と同じ 3cb13ce）を、このブランチの今のアプリ（daab2e8）で確かめた。M5 には ComfyUI がないため、ノード集のうち標準ライブラリだけで書かれた部分（`client.py`・`uploads.py`・`types.py`：H3cApp Connection の設定、互換性の判定、画像のアップロード、ジョブの追跡）をそのまま使い、「H3cApp Generate Video」ノードが組み立てるのと同じ本文（既定値、1 秒・8 steps・`landscape-medium`）を送った。

| 項目 | 結果 |
|---|---|
| 互換性（`auto`・`upload`・`path`） | どれも `compatible: True`（API v4）、`uploads_enabled: True` |
| `image_transfer` の選び方 | 127.0.0.1 では `auto` と `path` はパスのまま、`upload` だけアップロード（ノードの説明どおり） |
| `upload` で先頭の画像 | `upload:<id>` で送られ、検査（`/api/validate`）は問題なし、生成は 71.5 秒で完了（672×384、音声 32 kHz） |
| 先頭の画像 | 動画の 1 フレーム目と送った画像の PSNR 25.9 dB |
| 後片付け | 実行のあとアップロードは消えていた（`DELETE` が 404） |
| RefMod の強さ 1.0・1・0.5（キット 7 で 1.0 が失敗） | どれも検査に通った |

- ノード集の単体試験は ComfyUI 本体を前提にしており、M5 では動かしていない（キット 7 の Mac Studio で 28 件 OK）。
- RefMod の強さ 1 を受け付ける修正はこのブランチだけにある。公開中の 0.14.5（main）では、このノードの既定の強さ 1.0 は今も断られる。
- 道具：`~/H3cApp-models/issue19-run/cozooo_m5.py`・`cozooo_refmod_m5.py`。結果：`out/cozooo_m5`。

### ComfyUI の画面から（キット 17、Mac Studio M4 Max 128 GB）

同じアプリ（daab2e8 のコード）と同じノード集を、Mac Studio の ComfyUI の画面から動かした。どの例も 2 秒・8 steps・`landscape-medium`。秒数は ComfyUI の実行の開始から終了まで。

| 項目 | 結果 | 秒 |
|---|---|---|
| ノード集の単体試験 | 28 件、失敗 0・スキップ 0 | — |
| H3cApp Server Info | compatible、API v4、0.14.5 build 56。Connection の `config_json` にトークンの値はない | — |
| 01 文章から | OK（672×384、音あり） | 105.5 |
| 02 画像から（`auto`、127.0.0.1） | OK、1 フレーム目は先頭の画像。アップロードは 0 件（パスで渡った） | 116.4 |
| 10 RefMod を作って参照（**強さ 1.0 のまま**、latent_frames 4） | OK。キット 7 の「H3cApp rejected the request.」は出なかった | 110.4 |
| 06 拡大（`standard`、倍率 2） | OK（1344×768） | 105.3 |
| 途中で中断 | H3cApp のジョブは `cancelled`、続けての実行は OK | 101.8 |
| 自分のノード（ComfyUI-H3cApp-Jobs）と同居 | OK | 112.7 |
| 02 を `image_transfer=upload` | OK。実行の始めにアップロードが 1 件増え、終わったときに消えた | 115.1 |
| 02 を LAN のアドレス宛て（`http://<LAN>:8420`）で `auto` | OK。`auto` はアップロードを選び、終わったときに消えた。トークンなしで LAN のアドレスに送ると 401 | 115.7 |

- LAN の試験のために「ほかの機器から…」を一時的にオンにし、終わってからオフに戻した（待ち受けは 127.0.0.1 だけ、トークンは作り直された）。
- 結果のファイルにトークンの値はなかった。
- 気づいたこと：API で RefMod を作ると、H3cApp のウインドウに「RefMod『…』を作りました」の OK のシートが出て、次に触るまで残る（`projectMessage` で知らせる既存の動き）。

### 未確認

- ほかの機械（Linux など）の ComfyUI から LAN 越しに。今回の LAN の試験は同じ Mac の LAN のアドレス宛て。
- 例 04（Pika-H3-Flex の LoRA）と例 07（画像モデル）。

## Phase 1b　プロンプトだけのエンコード（2026-12-25）

`POST /api/encode/text`（`{"prompt", "text_encoder"?, "client_request_id"?}`）は、H3 自身のテキストエンコーダ（Qwen3-VL-32B）だけを動かすジョブ。結果は `GET /api/jobs/{id}/result` の safetensors で、Phase 1a の `POST /api/generate`（multipart）がそのまま受ける形（`source_profile` は `qwen3-vl-32b-l50-pre-final-norm`）。

- エンジン：`h3_text_rows_encode`（画像なしの生成と同じトークン化・同じエンコード。2,048 トークンを超えるとエンコーダを読み込む前に断る）と `h3_text_rows_write`（書いたものを読み戻し、識別値が一致しなければ断る）。生成と同じ作業キューで動き、GPU の共有ロックも持つ。
- `text_encoder` は `standard` のみ（軽量テキストエンコーダは `400` `unsupported_param`：その行を 32B のものとは名乗らない）。動画の設定のキーは `unknown_param`。通常の MiniMax-H3 でテキストエンコーダが入っているときだけ。エンコード中の生成・エンコードは `409` `busy`。
- ジョブは識別値・行数・出力元だけを記録し、プロンプトも行もディスクに書かない。ファイルはメモリに新しい 8 件（合計 96 MB）まで、再起動後は `410` `result_gone`。中止はエンコーダの 1 回が終わってから `cancelled`（結果は残さない）。
- ComfyUI ノード 0.3.0：**H3cApp Text Encode (MiniMax H3)** が CONDITIONING（float32 `[1, 行数, 5120]`、`minimax_token_tags` 全 1）を返す。受け取った行は H3cApp の識別値と照合する。例のワークフロー `H3cApp_text_encode_to_video`。

### 試験

- C：205 件。1・35・2,048 行の書き出しと読み戻し、タグ 0・NaN・-Inf・未知の出力元・0 行・2,049 行の拒否。
- Swift：335 件（スキップ 24、失敗 0）。うち `TextEncodeAPITests` 7 件（本文の検査、重複の判定、結果の 409・410・200、保持の上限、古い記録の読み込み、capabilities）。
- ノード：36 件（torch のない Mac ではノードの CONDITIONING 作成の 1 件をスキップ）。

### 実機（M5・24GB、このブランチのアプリ、試験プロジェクト）

猫のプロンプト、`landscape-medium`・2 秒・8 steps・seed 1919。終了後に元のプロジェクトを開き直した。

| 項目 | 結果 |
|---|---|
| 受付 | `202`、0.007 秒 |
| エンコード | 8.7 秒、35 行、進み 23 回（層の割合） |
| ファイル | 358,747 バイト、タグ全 1。C1 で取り出した 32B の行と値が一致 |
| JSON の生成とエンコード結果からの生成 | 映像・音声の潜在とも完全一致（1,645,056・23,808 バイト） |
| エンコード中の別の依頼 | エンコード・multipart の生成とも `409` `busy` |
| 同じ `client_request_id` | 同じプロンプトは同じジョブ（`200`）、違うプロンプトは `409` |
| 拒否 | 軽量エンコーダ `unsupported_param`、`seconds` `unknown_param`、空 `invalid_params` |
| 中止 | `cancelled`、結果は `409`、次のエンコードは完了 |
| 3,000 トークン | 0.3 秒で `failed`（トークン数を示す） |
| 記録 | `api-jobs.json` にプロンプトなし |
| 再起動後の結果 | `410` `result_gone`（ジョブは `completed` のまま） |
| ノードのクライアント | 7.1 秒、API で得たファイルと同じ行。長すぎるプロンプトは理由付きで失敗 |

### Mac Studio の ComfyUI の画面（ノード 0.3.0、キット 8）

M4 Max、ComfyUI 0.49.0、このブランチのアプリ 81ce2e6、試験プロジェクト。`landscape-medium`・2 秒・8 steps。

| 項目 | 結果 |
|---|---|
| ノードの単体試験（ComfyUI の Python、torch あり） | 36 件 OK（2 件はこの Mac にないファイルのためスキップ）。torch の CONDITIONING を作る試験も通った |
| 猫のプロンプト：Text Encode → 動画（seed 1919） | 102.7 秒（エンコード 3 秒、35 行）。進捗バーが出る。エンコードと動画のジョブの識別値が一致（torch のテンソルを通っても行は変わらない）。56 フレーム、AAC 2 ch |
| プロンプトの JSON 生成との比較 | 映像・音声の潜在とも完全一致 |
| 日本語のプロンプト（seed 7） | 102.6 秒、37 行。`POST /api/encode/text` を直接呼んだときと同じ識別値 |
| 長めのプロンプト | 104.6 秒、149 行。識別値が一致 |
| Text Encode 中の中断 | エンコードのジョブは `cancelled`、動画のジョブは作られない。続く実行は 104.8 秒で成功 |
| 3,000 トークン | 1.0 秒で失敗。画面に「the prompt is 3000 tokens; rows from 1 to 2048 can be sent back」 |
| `server_url` を Mac Studio の LAN のアドレス、トークンなし | 0.5 秒で失敗（H3cApp は 127.0.0.1 だけで待つため `unreachable`）。何も送られず、ジョブもない |
| これまでの例（ComfyUI 自身のテキストエンコーダ） | 106.3 秒、35 行 |
| RefMod の強さ `1`・`1.0`（`/api/validate`） | どちらも `valid: true` |

- ComfyUI は入力が同じノードを前回の結果で済ませるので、中断の試験ではプロンプトを変える必要がある（同じプロンプトでは中断が動画のジョブに当たり、それも `cancelled` になった）。

### 未確認

- H3cApp Text Encode の CONDITIONING を ComfyUI のほかのノード（H3cApp の動画ノード以外）につなぐこと。

## 外部条件と pi-H3（2026-12-25）

1a の「通常 H3・追加 LoRA なし」の次として、外部条件の生成で pi-H3 のアダプタを 1 つ使えるようにした。

- `params` の `"loras": ["<名前>"]`（または `{"name"}`）。`GET /api/loras` に登録した pi-H3 のアダプタだけ。その登録の強さ・ステップの規則・音声のシフトで、すべてのステップを省略せずに計算する（ノイズ除去の再利用なし）。`steps` の既定はアダプタのステップ数。
- 断るもの：pi-H3 でない LoRA・2 つ以上・`strength`・`sampler`・`audio_shift`（`400` `unsupported_param`）、アダプタと違うステップ数（`invalid_params`）、登録にない名前（`unknown_lora`）、読み込み中（`409` `lora_not_ready`）。LoRA の登録は変えない。
- 重複の判定にアダプタ（名前・パス・強さ・規則・シフト）を含める。アダプタのない依頼の判定値は前と同じ。
- `capabilities`：`external_conditioning.loras` が `{"pi_h3_only": true, "max": 1}`、`params.loras.adapters` に使えるアダプタ。
- ComfyUI ノード 0.4.0：動画のノードに `pi_h3_adapter`。スキル：`generate-conditioning --pi-h3 NAME`。

### 試験

- Swift：338 件（スキップ 24、失敗 0）。`loras` の読み取り、重複の判定（アダプタなしは前と同じ値）、登録にない名前の拒否。
- ノード：39 件。スキル：33 件。

### 実機（M5・24GB、このブランチのアプリ、試験プロジェクト）

MiniMax-H3 GGUF（曲線形式）と `pi_h3_2step_dwd_adapter`（画素ヘッド付き）。猫のプロンプトを `POST /api/encode/text` でエンコードした行、`landscape-medium`・2 秒・seed 1919。終了後に LoRA を元どおりすべてオフにし（`/api/draft` に `"loras": []`）、元のプロジェクトを開き直した。

| 項目 | 結果 |
|---|---|
| `capabilities` | 登録した 2 つのアダプタ（2 step・4 step）が並ぶ |
| 外部条件＋アダプタ（`steps` 省略） | 28 秒、2 ステップ・reuse 1・`quality` で記録 |
| 同じプロンプトの JSON 生成（同じアダプタ、2 ステップ） | 36 秒。映像・音声の潜在とも完全一致（1,645,056・23,808 バイト） |
| 動画 | 両方とも 672×384・56 フレーム、AAC 2 ch・32 kHz |
| 拒否 | DMAD の LoRA・4 ステップ・`strength`・2 つ・登録にない名前・`audio_shift` がそれぞれ理由付きの `400` |
| 外部条件の生成のあとの LoRA の登録 | 変わらない（すべてオフのまま） |

### Mac Studio の ComfyUI の画面（ノード 0.4.0、キット 9）

M4 Max、ComfyUI 0.49.0、ブランチ版 H3cApp 9d11a88（MiniMax-H3 GGUF）。pi-H3 1.5 の `pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors`（1 ファイル、画素ヘッド付き）を LoRA の一覧に登録して使い、終了後に一覧を元（空）に戻した。H3cApp Text Encode → 動画ノード（`steps` 2、`pi_h3_adapter` にアダプタの名前）、猫のプロンプト・`landscape-medium`・2 秒。

| 項目 | 結果 |
|---|---|
| `capabilities`・`/object_info` | `external_conditioning.loras` が `{"max": 1, "pi_h3_only": true}`、アダプタが並ぶ。ノードに `pi_h3_adapter` |
| 1 画面から文章→動画（seed 1919） | 40.3 秒。エンコードと動画のジョブの識別値が一致（35 行）。672×384・56 フレーム、AAC 2 ch。記録は 2 ステップ・reuse 1・`quality`・アダプタ（強さ 1） |
| 2 同じプロンプト・アダプタ・seed の JSON 生成 | 映像・音声の潜在とも完全一致。JSON 生成でオンになったアダプタは `"loras": []` の draft でオフに戻る |
| 3 外部条件の生成のあとの LoRA の一覧（seed 7） | 34.3 秒。アダプタはオフのまま |
| 4 `steps` 8 | 0.5 秒で画面にエラー（`400 invalid_params`、`samples in 2 steps`）。動画のジョブはできない |
| 5 登録にない名前 | 送る前にノードが断る（`unknown_lora`、登録済みのアダプタ名を示す）。ジョブはできない |
| 6 アダプタなし・`steps` 8 | 96.5 秒。記録は 8 ステップ・reuse 2・LoRA なし |

ノードの上では、アダプタの名前が長いと `pi_h3_adapter` の欄名が隠れる（表示だけ）。

### 未確認

- 画素ヘッドのないアダプタ、4 ステップのアダプタ。

## Phase 2　サンプリングと復号の分割：P2-1 エンジン（2026-12-25）

境界はデノイズ完了後の潜在。ComfyUI 本体の MiniMax H3 の潜在（映像 [B,24,T,H/16,W/16]・音声 [B,32,2,A] の組、17k+5 フレーム、どちらも正規化済み）と、H3cApp の `.h3lt` は軸・長さの規則・空間が同じ。

- 復号部分（音声 VAE・映像 VAE または pi-H3 の画素ヘッド・MP4）を `h3_decode_outputs` に切り出した。動作は変えていない。
- `h3_params.latent_only`：潜在を `save_latent_path` に書いて止まる（VAE も出力ファイルもなし）。`save_latent_path` がなければ断る。
- `h3_decode_latents`：渡された映像 F32 [24,T,H,W]・正規化済み音声 F32 [32,2,A] を FL2VA の VAE で復号して MP4 にする。大きさとフレーム数は生成と同じ検査。映像 VAE の保持も生成と同じ。
- CLI：`H3SPIKE_LATENT_ONLY=1`、`H3SPIKE_DECODE_LATENT=<file>`。

### 実機（M5・24GB、CLI、MiniMax-H3 GGUF、672×384・56 フレーム・8 ステップ・seed 1919、猫のプロンプト）

| 項目 | 結果 |
|---|---|
| 切り出し後の一括の生成と、切り出し前（C1 の A） | 潜在ファイル・RGB 生フレームがバイト一致。音声波形の識別値も同じ |
| 潜在だけ（`latent_only`） | 101.5 秒。潜在ファイルが一括の生成とバイト一致。MP4 は作られない |
| その潜在からの復号（`h3_decode_latents`） | 26.0 秒。RGB 生フレームが一括の生成とバイト一致、音声波形の識別値も同じ。MP4 は 672×384・56 フレーム、AAC 2 ch |

### 試験

- C：205 件。Swift：338 件（スキップ 24、失敗 0）。

### 未確認

- ComfyUI のノード（P2-3）。ComfyUI の VAE で H3cApp の潜在を復号したときの一致。

## Phase 2：P2-2 API（2026-12-25）

潜在の受け渡しは safetensors。アプリ内部の識別子・ローカルのパス・`.h3lt` そのものは渡さない。

- 形式：`video_latent` F32 [24,T,H,W]、`audio_latent` F32 [32,2,A]、`__metadata__` はちょうど `format_version` 1・`latent_space` `minimax-h3-av-normalized`・`model_family` `minimax-h3`・`frames`（17k+5、22〜362）・`fps` 24・`width`・`height`（16W・16H、768×1344 に収まる）。エンジンの読み取り（`h3_av_latents_parse`）が、ヘッダ長（64 KiB まで）、64 ビットの掛け算のあふれ、`data_offsets` の範囲と連続、形とフレーム数・大きさの対応、有限値を確かめる。識別値は形と値から（並びが違っても同じ値）。
- 通常 H3 と pi-H3 の区別はファイルに入れない。画素ヘッドのないアダプタの潜在は通常 H3 と同じ空間で、同じ VAE で復号する。画素ヘッドのあるアダプタは潜在を出せない（下）。
- `POST /api/generate`（multipart）の `"output": "latent"`：DiT の後で止まり、結果は潜在のファイル（`GET /api/jobs/{id}/result`、メモリに新しい 8 件・192 MB まで）。プロジェクトには何も書かない。`-x2` の大きさと画素ヘッド付きの pi-H3 アダプタは `400` `unsupported_param`。
- `POST /api/decode`（multipart：`latent`、任意の `params` は `client_request_id` だけ）：ジョブとして復号し、MP4 をプロジェクトに保存。記録は `decodedLatents`（識別値・フレーム数・大きさ）だけで、「設定を戻す」「続きを生成」はその旨を表示する。受け取りは文章条件と同じ（メモリ上・上限つき・同時 2 件・ファイル名は読まない）。一時ファイルは作らないので、残すものもない。上限は 362 フレーム・1344×768 の大きさ（約 42 MB）。
- 選んでいるモデルとの不整合：`model_family` などメタデータが違えば `400` `invalid_latents`。通常の MiniMax-H3 でなければ `409` `unsupported_model`、VAE がなければ `409` `no_vae`。
- フォームと下書きは変えない。ジョブは一度に 1 つ（復号中の生成・エンコード・別の復号は `409` `busy`、画面の生成ボタンも押せない）。`POST /api/cancel`、`client_request_id` の重複判定。
- スキル：`generate-conditioning --latent-out FILE`、`decode-latents FILE`、`fetch-result ID OUT`。

### 試験

- C：潜在の読み書き 109 件、外部の文章の行 205 件。
- Swift：349 件（スキップ 24、失敗 0）。うち潜在の API 11 件。
- スキル：35 件。

### 実機（M5・24GB、このブランチのアプリ、試験プロジェクト）

MiniMax-H3 GGUF。猫のプロンプトを `POST /api/encode/text` でエンコードした行、`landscape-medium`・2 秒・8 ステップ・seed 1919。終了後に元のプロジェクトを開き直し、トークンのファイルが消えていることも確かめた。

| 項目 | 結果 |
|---|---|
| `capabilities` | `decode`（`latent` の上限 41,636,616 バイト）、`external_conditioning.params.output` が `video`・`latent` |
| 一括（`"output": "video"`） | 672×384・56 フレームの MP4 と `.h3lt` |
| 潜在だけ（`"output": "latent"`） | 51.7 秒。1,669,200 バイトの safetensors。映像・音声とも一括の `.h3lt` とバイト一致。プロジェクトのファイルは増えない |
| その潜在の復号（`POST /api/decode`） | 27.1 秒。672×384・56 フレーム、AAC 2 ch。記録はプロンプトが空で `decodedLatents`。同じ `client_request_id` で同じジョブ（`"duplicate": true`） |
| 一括と分割の一致（`H3_DEBUG_HASHES=1`） | エンコーダに渡す RGB（56 フレーム）・音声波形の識別値が、一括と 2 回の復号で同じ。音声のストリームも一致 |
| MP4 の映像のストリーム | 一括と復号で違う（PSNR 平均 52.0 dB）。同じ潜在を 2 回復号しても違うので、H.265 のハードウェアエンコーダが毎回わずかに違うファイルを作るためで、分割によるものではない |
| 復号中 | 外部条件の生成・別の復号は `409` `busy`。`POST /api/cancel` で `cancelled`、MP4 は残らない |
| 拒否 | `-x2`・画素ヘッド付きアダプタ・`output` の値違いは `400`。JSON の `/api/decode` は `415`、`latent` パートなしは `400` `missing_part`、`model_family` 違いは `400` `invalid_latents` |

### 未確認

- ComfyUI のノード（P2-3）。ComfyUI の VAE で H3cApp の潜在を、H3cApp で ComfyUI の潜在を復号したときの一致。
- 362 フレーム・1344×768 の最大の潜在の受け取りと復号。

## Phase 2：P2-3 ComfyUI のノード 0.5.0（2026-12-25）

ComfyUI の MiniMax H3 の音声付き動画の `LATENT`、`{"samples": NestedTensor((video [1,24,T,H,W], audio [1,32,2,A]))}`（float32、正規化済み）を、H3cApp の潜在の safetensors と行き来させるノードを 2 つ足した。この形は ComfyUI の `EmptyMiniMaxH3LatentAV` と同じで、`.h3lt` と同じ並びにバッチの次元を付けたもの。

- **H3cApp Latent from Conditioning**：入力は動画のノードと同じ。ただし `copy_video` はなく、`size_profile` に `-x2` は出さない。`"output": "latent"` で送り、結果のファイルを H3cApp が示す SHA-256 と照らして `LATENT` にする。
- **H3cApp Decode Latent**：`LATENT` を `POST /api/decode` に送り、MP4 のパスと `job_id` を返す。`copy_video` と動画のプレビューは動画のノードと同じ。
  - 送る前に断るもの：バッチ 1 でない、ノイズマスクがある、映像だけの潜在、チャンネル数の違い、フレーム数（5k+2、7〜107）、偶数でない大きさや 768×1344 を超える大きさ、音声の長さの違い、有限でない値。
  - 受け付けた時点の `latents.sha256` が送ったものと違えば、ジョブを取り消す。
- 例のワークフロー `H3cApp_latent_split`：H3cApp Text Encode → H3cApp Latent from Conditioning → H3cApp Decode Latent。

### 試験

- ノード：55 件（torch がないためスキップ 2）。
  - 形の換算、書き出しと読み戻し、拒否 10 種、ファイルの不備 6 種、P2-2 で H3cApp が書いたファイルの読み取りと識別値。
  - 偽の H3cApp に対する潜在の生成・復号・ダウンロード・識別値の不一致。
  - ノードの登録、例のワークフローの入力名。
  - プレビューの JS がデコードのノードにも効くこと。

### 実機（M5・24GB、このブランチのアプリ、試験プロジェクト）

ノードを ComfyUI と同じ読み込み方で読み、P2-2 と同じ猫の行・設定で動かした（torch がないため、`CONDITIONING` と `LATENT` の中身は入れ子のリスト）。終了後に元のプロジェクトを開き直し、トークンのファイルが消えたことも確かめた。

| 項目 | 結果 |
|---|---|
| 潜在で止める生成（`client.run(output="latent")`） | 49.6 秒。識別値 f1b7699e… で P2-2 と同じ、値もバイト一致。プロジェクトのファイルは増えない |
| H3cApp Decode Latent | 27.3 秒。プロジェクトに 672×384・56 フレームの HEVC と AAC 2 ch。記録は `decodedLatents`。音声のストリームは P2-2 の復号と一致 |
| `copy_video=yes` | `output/H3cApp` にダウンロード。H3cApp のプロジェクトの MP4 とバイト一致。ノードの表示は動画 |
| ノイズマスク付き | 送る前に `invalid_latents`。H3cApp にジョブは増えない |
| 停止（3 秒後に中断） | ノードは中断。H3cApp の `decode` ジョブは `cancelled`、出力なし |

### Mac Studio の ComfyUI の画面（ノード 0.5.0、キット 10）

M4 Max、ComfyUI 0.49.0、このブランチの H3cApp（MiniMax-H3 GGUF）。torch のテンソルで動かした。猫のプロンプト、`landscape-medium`、2 秒、8 ステップ、seed 1919。終了後に元のプロジェクトを開き直し、トークンのファイルが消えたことと、LoRA の一覧が空のままであることを確かめた。

| 項目 | 結果 |
|---|---|
| 1 `H3cApp_latent_split` | 102.7 秒。ジョブは `text_encode`・`latent`・`decode` の 3 つ。`latent` の出力はなく、MP4 は decode の 1 本だけ増えた。`latents.sha256` は latent と decode で同じ（55f789e1…）。672×384・56 フレーム、AAC 2 ch・32 kHz。記録の `decodedLatents` は [24,17,24,42]・[32,2,93]。`size_profile` に `-x2` はない |
| 2 同じ設定の JSON 生成との比較 | 映像・音声の潜在ともバイト一致（1,645,056・23,808 バイト）。復号したフレームは 56 フレームすべて一致、音声の MD5 も一致 |
| 3 `copy_video=yes` | 23.2 秒（上流はキャッシュ、増えたのは `decode` だけ）。ノードの下で再生でき、プロジェクトの MP4 とバイト一致。`auto` に戻すとプレーヤーが消え、ノードも縮む |
| 4 停止（音声 VAE の段階） | `decode` ジョブは `cancelled`、出力なし。ComfyUI は `Processing interrupted` |
| 5 ComfyUI の `EmptyMiniMaxH3LatentAV`（672×384・56） | ComfyUI の NestedTensor をそのまま受け付け、ほぼ一様な灰色の動画になった。length 5 と `SetLatentNoiseMask` は送る前に `invalid_latents`。ジョブは増えない |
| 6 ComfyUI の `VAEDecode`（H3cApp が取り込んだ FL2VA の映像 VAE を `models/vae` に置いた） | H3cApp の MP4 に対して PSNR 平均 45.07 dB・最小 43.60 dB。正規化の扱いは合っている |
| 6 逆向き（ComfyUI の `VAEEncode` の映像 ＋ H3cApp の音声の潜在 → H3cApp Decode Latent） | 動いた。PSNR 平均 39.02 dB・最小 36.80 dB（符号化と復号の往復の分）、音声の MD5 は一致 |
| 6 ComfyUI の `VAEDecodeAudio`（H3cApp が取り込んだ音声 VAE） | 無音。このファイルは公開時の形（weight norm の `weight_g`/`weight_v`、`latents_mean`/`std` は `config.json`）で、ComfyUI の MiniMaxH3AudioVAE は decoder の重みを読めない |

ほかに気づいたこと：

- 復号だけの動画は、記録の `seed` が "0" で、ファイル名が `_seed0` になる（下で直した）。
- Decode Latent が失敗した回は、前の回のプレーヤーがノードの下に残る（下で直した）。
- この ComfyUI（PyAV 19.1.0）の `SaveVideo` は、32 kHz の音声を付けると `avcodec_send_frame()` のエラーで落ちる。H3cApp のノードとは無関係。

### キット 10 で見つかった 2 点の修正（ノード 0.5.1）

- 復号だけの動画は `<日時>_decoded.mp4` という名前になり、記録の `seed` は空になった。`GET /api/project` の `videos[]` には `seed` が付かず、プロジェクトの一覧の説明は「シード」の代わりに「潜在から復号」と出る。以前の記録（`seed` "0"）も同じように扱う。
- ノードの実行が失敗したときと止めたときは、ComfyUI が送る `execution_error`・`execution_interrupted` を受けて、前の回のプレーヤーを消し、ノードの高さを縮める（そのノードの回だけ）。
- 試験：Swift 350 件（失敗 0）、ノード 55 件（torch がないためスキップ 2、JS は 18 項目）。
- M5 の実機：P2-2 の潜在を H3cApp Decode Latent で復号すると、次のとおりだった。
  - 26.4 秒で `20261225-204750_decoded.mp4` ができた。
  - 記録は `seed` が空で、`decodedLatents` の識別値は f1b7699e…。
  - `videos[]` の項目に `seed` はない。
  - 音声のストリームは以前の復号と一致した。

### Mac Studio の ComfyUI の画面（ノード 0.5.1、キット 11）

M4 Max、ComfyUI 0.49.0、2dcb7d5 の H3cApp（MiniMax-H3 GGUF）。終了後に元のプロジェクトを開き直し、トークンのファイルが消えたことと、LoRA の一覧が空のままであることを確かめた。

| 項目 | 結果 |
|---|---|
| 1 `H3cApp_latent_split` | 106.9 秒。`20261225-212033_decoded.mp4`。記録の `seed` は空、`decodedLatents` はキット 10 と同じ 55f789e1…。`videos[]` の項目に `seed` はない。H3cApp の一覧は「潜在から復号」。同じ設定の JSON 生成は `_seed1919.mp4` で、一覧は「シード 1919」 |
| 2 Decode Latent の失敗（length 5 の空の潜在） | 送る前に `invalid_latents`、ジョブは増えない。前のプレーヤーが消え、ノードの高さは 359 から 150。つなぎ直すとプレーヤーが戻る（359） |
| 3 Decode Latent の停止（音声 VAE の段階） | `decode` ジョブは `cancelled`、出力なし。前のプレーヤーが消え、359 から 150 |
| 4 Video from Conditioning の失敗（登録にないアダプタ名） | 送る前に `unknown_lora`、ジョブは増えない。前のプレーヤーが消え、521 から 294 |
| 5 ほかのノードの失敗 | 実行中の失敗（つないでいない 2 つ目の Text Encode が `unreachable`）でも、実行前の検証エラー（存在しないファイルの `LoadImage`）でも、Decode Latent のプレーヤーは残る |

もう 1 つ見つかった：ノードの JS はプレーヤーの部品を消すが、ComfyUI の画面が持つそのノード id の最後の出力（`app.nodeOutputs`）は残る。そのため、次のことが起きる。

- 失敗のあとでワークフローのタブを切り替えて戻ると、前の動画のプレーヤーがまた出る。
- 同じ id の別のノードを読み込むと、そのノードに前の動画が出ることがある（動画を出さない Latent from Conditioning の下に出た）。

### ノード 0.5.2：ComfyUI が覚えている前の動画（キット 12）

0.5.2 では、プレーヤーを消すときに、ComfyUI がノード id ごとに覚えている出力（`app.nodeOutputs[id]`）からも `images`・`animated` を消すようにした。あわせて、グラフを読み込んだとき（`loadedGraphNode`）に、動画を出さない H3cApp のノードが自分の id に残っていた動画を消すようにした。試験はノード 55 件（torch がないためスキップ 2、JS は 23 項目）。

Mac Studio（キット 11 と同じ H3cApp、ComfyUI 0.49.0）での結果は次のとおり。

| 項目 | 結果 |
|---|---|
| 1 失敗（length 5）のあとのタブの切り替え・再読み込み | プレーヤーは戻らない。高さ 150、`nodeOutputs["3"]` は `text` だけ |
| 2 停止のあとのタブの切り替え | プレーヤーは戻らない |
| 3 同じタブに別のグラフを読み込む | **直っていない。** 今のタブの名前を付けて `app.loadGraphData` で読み込むと、id 2 の Latent from Conditioning の下に前の動画が出る。名前なしでは新しいタブになり、出ない |
| 4 成功した回の動画 | タブを切り替えても残る。ブラウザの再読み込みで出力は消えるが、ノードの高さは保存されたまま |
| 5 キット 11 の 2・5 | 変わらない |

3 の原因：ComfyUI のフロントエンドは次の順に動く。このため `loadedGraphNode` の時点では消すものがなく、そのあとでタブが覚えていた出力が戻る。利用者がテンプレートを開いたりファイルを落としたりする操作は、この版ではたいてい新しいタブになる。

1. `app.clean()` で出力を空にする。
2. ノードを読み込み、`loadedGraphNode` を呼ぶ。
3. そのタブの ChangeTracker の `restore()` が、覚えていた出力を id で戻す。

### ノード 0.5.3：出力が戻ったあとの確かめ（キット 13）

0.5.3 では、動画を出さない H3cApp のノード（Text Encode・Latent from Conditioning）が自分の id に残った動画を消す確かめを、出力が戻ったあとにもするようにした。

- `setup` で `app.loadGraphData` を包み、読み込みが終わったところでグラフ全体を見る。
- `loadedGraphNode` からも、今の処理が終わったあと（`setTimeout` 0）にもう一度見る。
- `app.nodeOutputs[id]` は項目ごと置き換える。いったん消し、動画以外が残るときだけ入れ直す。

試験はノード 55 件（torch がないためスキップ 2、JS は 28 項目）。

Mac Studio（キット 11 と同じ H3cApp、ComfyUI 0.49.0）での結果は次のとおり。すべて合格。

| 項目 | 結果 |
|---|---|
| 1 同じタブに、今のタブの名前で別のグラフを読み込む（キット 12 の 3） | Latent from Conditioning（id 2）・Decode Latent（id 3）とも動画は出ない。`nodeOutputs` は `text` だけ。読み込み直後・300 ms 後・6 秒後とも同じ。Video from Conditioning のグラフを同じタブに読み込み直しても、前の動画は戻らない |
| 2 画面のファイル入力（メニューの「開く」）で開く | 新しいタブになり、動画は出ない。`nodeOutputs` は空 |
| 3 失敗（length 5）のあとのタブの切り替え | プレーヤーは戻らない（359→150） |
| 4 成功した回の動画 | タブを切り替えても残る（高さ 359） |
| 5 停止・ほかのノードの失敗 | 停止で消える（復号ジョブは cancelled）。LoadImage の検証エラーでは残る。コンソールに `H3cApp` の警告・エラーはない |

### 未確認

- ComfyUI の音声 VAE で H3cApp の音声の潜在を復号する（ComfyUI の形式の音声 VAE ファイルが要る）。
- 362 フレーム・1344×768 の最大の潜在。

## Phase 2：P2-4 潜在から作り直す（2026-12-26）

ComfyUI の KSampler の `denoise` と同じ意味で、受け取った潜在から映像を作り直す。

- エンジン：`h3_params.denoise`（0 は未指定、0 より大きく 1 以下）。1 未満のときは、`steps / denoise`（切り捨て）ステップの通常 H3 の σ の並びを作り、その最後の `steps + 1` 個を使う。8 ステップ・0.6 なら 13 ステップの並びの最後の 8 ステップ（σ 0.950495064 から 0）。初期の潜在が要り、`video_sigmas` とは併用できない。pi-H3 と Flex は断る。潜在の音声は、どのステップでもそのまま保つ（音声の σ 0）。外部の文章の行と初期の潜在を一緒に使えるようにした。
- API：`POST /api/generate`（外部条件）に任意の `latent` パート（P2-2 の safetensors）と `params.denoise` を足した。
  - 大きさと長さは潜在のもの。`seconds`・`size_profile` は `400` `unsupported_param`。pi-H3 アダプタも `400` `unsupported_param`。潜在のない `denoise` は `400` `invalid_params`。
  - 潜在は一時ファイル（`.h3lt`）に書き、読み戻して識別値を確かめてからエンジンに渡す。生成が終わるか始まらなかったときに消す。
  - ジョブと動画の記録には、潜在の識別値・形・フレーム数・大きさと `denoise` を残す。潜在そのものは残さない。重複判定の値にも潜在の識別値と `denoise` を入れた。
- ノード 0.6.0：Video from Conditioning と Latent from Conditioning に、任意の `latent`（LATENT）と `denoise`（0.01〜1、既定 1）を足した。
  - 送る前に、古い H3cApp（`parts.latent` か `params.denoise` がない）、pi-H3 アダプタ、音声がすべて 0 の潜在を断る（音声がすべて 0 の潜在は、のちに無音の動画を作るように変えた。末尾の節）。
  - H3cApp が受け取った潜在の識別値が違えば、ジョブを取り消す。
  - 例のワークフロー `H3cApp_regenerate_from_latent`（Latent from Conditioning で 1 本作って復号し、denoise 0.6 で作り直す）。

### 試験

- C：`make test` で失敗なし。潜在の読み書き 113 件、外部の文章の行 205 件。
- Swift：357 件（スキップ 24、失敗 0）。うち作り直し 7 件。
- ノード：58 件（torch がないためスキップ 2）。

### CLI（M5・24GB）

672×384・49 フレーム・8 ステップ・seed 1919、猫のプロンプト、int8 キャッシュ。

| 項目 | 結果 |
|---|---|
| 初期の潜在なし（変更前と比べる） | `.h3lt` と RGB が変更前の結果とバイト一致 |
| denoise 0.6 と、同じ σ の並びを手で渡したとき | `.h3lt`・RGB ともバイト一致 |
| 外部の文章の行 + 初期の潜在 + denoise 0.6 | テキストエンコーダを使わずに終わる。映像は文章エンコーダを使った場合と同じ |
| denoise 0.6 と 1 | 音声の潜在は初期の潜在とバイト一致。映像は変わる |

### 実機（M5・24GB、このブランチのアプリ、試験プロジェクト）

P2-2 の潜在（672×384・56 フレーム、seed 1919）と猫の行を使い、8 ステップ・seed 7 で作り直した。終了後に元のプロジェクトを開き直し、トークンのファイルが消えていることも確かめた。

| 項目 | 結果 |
|---|---|
| `capabilities` | `parts.latent`（上限 41,636,616 バイト）と `params.denoise` |
| 拒否 | 上の 4 種類と、`denoise` 0・`model_family` 違い（`400` `invalid_latents`）。どれもジョブは作られない |
| denoise 0.6・潜在だけ | 82.6 秒（起動後の最初の生成）。音声の潜在は入力とバイト一致、映像は変わる。同じ `client_request_id` で同じジョブ、`denoise` を変えると `409` `client_request_id_conflict` |
| denoise 0.6・動画 | 109.0 秒。672×384・56 フレームの MP4。その `.h3lt` は潜在だけのジョブの結果とバイト一致。記録は `custom-672x384`・2 秒・8 ステップで、`initialLatents` と `denoise` 0.6 を持つ |
| denoise 1 | 音声の潜在は入力とバイト一致、映像は 0.6 と違う |
| 一時ファイル | 終了後に `H3cApp_initial_*.h3lt` は残らない |
| ノード 0.6.0（ComfyUI と同じ読み込み方） | Latent from Conditioning の経路の潜在が API の結果とバイト一致。Video from Conditioning の MP4 はプロジェクトに入り、記録に識別値と `denoise` が残る。pi-H3 アダプタは送る前に断り、ジョブは作られない |
| 音声がすべて 0 の潜在（Empty MiniMax H3 AV Latent の形）・denoise 1 | 映像はノイズから作られるが、音は一定のうなり（平均 −25.9 dB）。0 の音声の潜在は無音に復号されない。ノードでは送る前に断るようにした |

### 未確認

- Mac Studio の ComfyUI の画面での作り直し → 下のキット 14 で確認済み。
- ComfyUI のサンプラーで同じ σ を使ったときとの一致。

## Phase 2：P2-5 映像・画像から潜在を作る（2026-12-26）

ComfyUI の VAE Encode にあたるもの。音つきの動画か画像を、H3cApp の映像・音声 VAE で P2-2 の形の潜在にエンコードする。

- エンジン：`h3_av_latents_encode`（RGB24 のフレームと 32 kHz ステレオの音から）と `h3_av_latents_from_media`（ファイルから）、`h3_media_probe`。
  - 映像は ComfyUI と同じく 17 フレームずつの区切りに分け、それぞれ因果の履歴なしで始める。最後の区切りは最後のフレームの複製で埋める。2D 畳み込みの形を使う。
  - エンコーダは 1 回に 1 区切りずつ呼ぶ。進みと取り消しは 17 フレームごと。
  - 音はフレームの長さ（A·800 サンプル）にそろえる。短い音と音のない動画は無音で埋めてエンコードする。全部 0 の潜在にはしない。
  - ファイルは AVFoundation で 24 fps に並べ、大きさいっぱいに拡大縮小して中央で切る。画像は同じ絵を全フレームに使う静止画で、音は無音。
- API：`POST /api/encode/video`（multipart）。`media`（MP4・QuickTime・PNG・JPEG、先頭のバイトで判定、512 MiB まで）か `frames`（safetensors：`frames` U8 [F,H,W,3] と任意の `audio` F32 [2,L]）のどちらか一つと、任意の `params`。
  - `params` は `size_profile`（`-x2` なし。既定は絵の形に合う中サイズ）、`seconds`、`start`、`client_request_id`。`frames` では大きさ・長さ・開始の指定は `400` `unsupported_param`。
  - ファイルは一時ファイルに書き、ジョブが終わったら消す。プロジェクトには何も書かない。一度に 1 件。実行中は生成もエンコードも `409` `busy`。
  - ジョブ（`kind` `encode_video`）は送ったものの識別値・大きさ・開始を `source` に持ち、結果は潜在のファイル（`"output": "latent"` と同じ保持）。
- ノード 0.7.0：H3cApp Encode Video（`images`・任意の `audio` から LATENT）。
  - 1 枚なら静止画（`still_seconds`）。長い並びは最初の 17k + 5 フレームを使う。torch で大きさをそろえ、音を 32 kHz ステレオにする。
  - フレームと音を `frames` パートで送り、受け取ったものと返った潜在の識別値を確かめる。
  - 例のワークフロー `H3cApp_encode_picture_and_regenerate`（`example.png` を 2 秒の静止画にして復号し、denoise 0.7 で作り直す）。

### 試験

- C：`make test` で失敗なし。潜在の読み書きとエンコードの引数 122 件。
- Swift：364 件（スキップ 24、失敗 0）。うちエンコード 7 件。
- ノード：62 件（torch がないためスキップ 2）。

### CLI（M5・24GB）

P2A.mp4（P2-2 の生成、672×384・56 フレーム、音あり）とその 0 フレーム目の画像を使った。

| 項目 | 結果 |
|---|---|
| ファイル・56 フレーム | 映像 [24,17,24,42]、音声 [32,2,93]。映像 60.0 秒、音 0.3 秒 |
| 1 回に全区切り（変更前）と 1 区切りずつ | 56 フレーム 72.4 秒 → 60.0 秒、22 フレーム 35.7 秒 → 24.3 秒。差は最後の 2 ステップで相対 7.6e-8（丸めの差） |
| 2D の形と Conv3d の形 | 298.1 秒。映像の相対差 3.3e-6、音声はバイト一致 |
| 続きの潜在（既存の読み方）と比べる | 映像の相対差 2.4e-8、音声はバイト一致 |
| 縦長 384×672・22 フレーム、1 秒目から 22 フレーム | 形どおり [24,7,42,24]・[24,7,24,42] |
| 音のない動画 | 「音なしでエンコード」と記録。映像は音つきの動画とバイト一致、音声は静止画の無音とバイト一致 |
| JPEG の静止画 | PNG と同じく読める |
| 拒否 | 1.5 秒目から 56 フレーム（足りない）、幅 680（32 の倍数でない） |
| 往復（エンコードして復号） | 元のフレームとの PSNR 平均 37.4 dB（最小 36.5）。音は元 −38.2 dB／最大 −21.0 dB に対し −38.1／−21.5 dB |
| 静止画の潜在を復号した音 | 平均 −91.0 dB、最大 −78.3 dB（無音。うなりにならない） |

- 読み方の確かめ：AVFoundation で読んだフレームは元のフレームと 44.8〜46.6 dB、ffmpeg で復号したフレームと 54.6 dB で、ずれはない。そのフレームを `frames` の形で渡すと、ファイルからの潜在とバイト一致した。
- 潜在の数値は小さな画素の差に敏感：ffmpeg で復号したフレームでは映像の潜在が相対 6.1%、圧縮前の元のフレームでは 18.6% 違う。ただし復号した絵の PSNR は 38.2 dB と 37.4 dB でほぼ同じ（差は MP4 の圧縮の分）。

### 実機（M5・24GB、このブランチのアプリ、試験プロジェクト）

終了後に元のプロジェクトを開き直し、トークンのファイルが消えていることも確かめた。

| 項目 | 結果 |
|---|---|
| `capabilities` | `encode_video`（`available`、パート・パラメータ・形式）。`endpoints` に `POST /api/encode/video` |
| 拒否 | パートなし `400` `missing_part`、両方 `400` `invalid_params`、GIF・種類違い・読めない動画 `415` `unsupported_media`、23 フレーム `400` `invalid_frames`、`frames` と `seconds` `400` `unsupported_param`、`-x2`・`seconds` 0 `400` `invalid_params`、未知のキー `400` `unknown_param`、足りない動画 `400` `media_too_short`、JSON の本文 `415`。どれもジョブは作られず、一時ファイルも残らない |
| ファイル（P2A.mp4） | 61.6 秒。CLI の結果とバイト一致、識別値も一致。同じ `client_request_id` で同じジョブ、開始を変えると `409` `client_request_id_conflict` |
| 画像（2 秒の静止画） | 56 フレーム。CLI の結果とバイト一致 |
| `frames` パート（元のフレームと音、43,949,784 バイト） | 受け取った識別値が送ったものと一致。ファイルからの潜在との相対差 18.6%（CLI で同じフレームを渡したときと同じ値） |
| 15 秒の静止画（362 フレーム）の取り消し | 1 回に全区切りでは 353.9 秒かかった。1 区切りずつに変えて 6.1 秒。実行中はエンコードも生成も `409` `busy` |
| ファイルの潜在から作り直す（denoise 0.6・8 ステップ）・復号 | 作り直しは完了し、音声の潜在は入力とバイト一致。復号は 672×384・56 フレームの HEVC と AAC ステレオ |
| 一時ファイル | 終了後に `H3cApp_encode_*` は残らない。プロジェクトに増えたのは復号の動画だけ |
| スキル `encode-media`（448×256・1 秒の静止画） | 39 フレームの潜在をファイルに書き出した。開いているプロジェクトは変わらない |

### Mac Studio の ComfyUI の画面（ノード 0.7.0、キット 14）

アプリは 4a710f1。M4 Max、MiniMax-H3 GGUF、ComfyUI の Python は torch 2.16.0・PyAV 19.1.0 で、torchaudio は入っていない。結果は `~/H3cApp-models/issue19-run/macstudio-kit14`。

| 項目 | 結果 |
|---|---|
| A1 例 `H3cApp_regenerate_from_latent` | 合格（244.5 秒）。作り直したジョブに `initial_latents`（最初の 1 本の潜在と同じ識別値）と `denoise` 0.6。構図は残り、細部が変わる。音の大きさは 2 本とも −42.3 dB |
| A2 Empty MiniMax H3 AV Latent（音声すべて 0）・denoise 1 | 合格。断られず、「the latent's sound is all zeros; the video's sound will be silent」。音は平均 −91.0 dB |
| B3 静止画（672×384 の PNG、大きさの変換なし） | 静止画で無音。ノードと API の潜在は映像で相対差 0.274（音声は一致） |
| B4 1920×1080 の PNG・auto | 合格。[24,17,24,42]、中央で切れる。API との相対差 0.370（色のチャンクを除くと 0.228）、復号した絵どうしは 44 dB |
| B5 Load Video → Get Video Components → Encode Video（音つき） | 合格。fps 24.0、56 フレーム、復号した音 −38.1 dB（元 −38.2 dB）。API との相対差は映像 0.198、音声 1.7e-6 |
| B6 48 kHz の音 | torchaudio がないため「resampling it to 32 kHz needs torchaudio」。ジョブは作られない |
| B7 例 `H3cApp_encode_picture_and_regenerate`（`example.png`、denoise 0.7） | 動作するが、作り直した動画は元の女の子の絵ではなく家と道の景色（静止画との差 13.4 dB） |
| B8 エンコードした動画から作り直す（denoise 0.6） | 合格。動きは元のまま描き直され、音は −38.1 dB で元のまま |
| B9 エンコードの途中で停止 | 合格。停止の約 4 秒後にジョブが `cancelled` |
| B10 21 フレーム | 合格。送る前に「latents need at least 22」 |

- B3 の違いの原因：キットの PNG（ffmpeg で動画から取り出したもの）に cICP（BT.709 の原色と伝達特性）が入っている。
  - H3cApp の画像の読み込みはこれを使って色を変換し、絵が暗くなる（平均の R 75 → 64）。ComfyUI の LoadImage（PIL）は使わない。
  - cICP・gAMA・cHRM を除いた PNG では、API の潜在がノードとバイト一致した。gAMA・cHRM だけを除いても 0.274 のまま。
  - Encode Video の計算は API と同じで、違いは画像ファイルの色の扱いから来る。
- B7 の原因：H3 の σ の並びはシフト 12 で、denoise に対する最初の σ が高い。8 ステップで、denoise 0.2 → σ 0.756、0.3 → 0.842、0.4 → 0.897、0.6 → 0.950、0.7 → 0.970。0.7 ではほぼノイズから描き直すので、絵を表さない一般的なプロンプトでは中身が入れ替わる。
  - M5 で同じプロンプト、猫の静止画（672×384・56 フレーム）、8 ステップ・seed 7 で試した。
    - 0.2・0.3：猫と毛糸は残る。静止画との差は 29.8 dB・27.2 dB。
    - 0.4：毛糸がコップに変わる（25.0 dB）。
    - 動きは 0.2〜0.4 では小さい（最初と最後のフレームの差 41.0〜30.5 dB）。
- キット 14 のあとに変えたこと（ノード 0.7.1）：
  - 例 `H3cApp_encode_picture_and_regenerate` の denoise を 0.3 にした。
  - API の説明とノードの README に 2 つを書き足した。
    - denoise ごとの最初の σ。
    - PNG の色の情報で、ノードと API の潜在が違うこと。

### 回転の情報を持つ動画（縦撮り）

使った動画：
- 猫の動画（672×384、56 フレーム）に、ffmpeg で回転の情報（display matrix）を付けたもの。90°・180°・270° の 3 つ。
- 比べる相手として、同じ向きに画素そのものを回した動画（回転の情報なし）。
- iPhone の既定の形式に近いものとして、回転の情報（90°）を持つ HEVC 10 ビット。

CLI でエンコードしてから復号した。

| 動画 | エンコードの大きさ | 画素を回した動画との潜在の相対差 | 復号して元の動画（表示の向き）と比べた PSNR（Y） |
|---|---|---|---|
| 90° | 384×672 | 映像 0.137、音声は一致 | 38.1 dB |
| 270° | 384×672 | 映像 0.141、音声は一致 | 38.1 dB |
| 180° | 672×384 | 映像 0.136、音声は一致 | 38.2 dB |
| 画素を回した 90° | 384×672 | — | 38.2 dB |
| HEVC 10 ビット・90° | 384×672 | — | 39.4 dB |

- どれも表示される向きのままエンコードされ、復号した絵の向きは元の動画の表示と同じだった。向きを取り違えると PSNR は 10.4 dB になる。
- 映像の潜在の相対差は、画素を回した動画を x264 で圧縮し直したことによるもの。わずかな画素の差でも潜在は数 % 以上違う（上の P2-5 の結果と同じ）。
- 大きさの既定（`size_profile` なし）は、回転を当てた表示の大きさから選ぶ。コードで確かめた：`h3_media_probe` は `preferredTransform` を当てた大きさを返す。
- 1 本あたりのエンコードは約 60 秒（384×672・56 フレーム、M5）。

### 未確認

- torchaudio のある ComfyUI での 48 kHz の音の変換。
- 大きなサイズ（960×544 以上）と 15 秒の動画を最後までエンコードしたときの時間とメモリ。

## P2-4 の変更：音声がすべて 0 の潜在からは無音の動画（2026-12-26）

ComfyUI の Empty MiniMax H3 AV Latent のように音声の潜在がすべて 0 のとき、P2-4 のノードは断っていた（0 は復号すると一定のうなりになるため）。これを、断らずに無音の動画を作るように変えた。

- エンジン：初期の潜在の音声がすべて 0 なら、無音の波形を音声 VAE でエンコードした潜在（P2-5 と同じ関数 `h3_audio_latent_of_wave`）に置き換え、それをどのステップでも保つ。0 でない音声は従来どおりそのまま使う。
- API：`external_conditioning.params.denoise.all_zero_audio` が `silence`。
- ノード 0.7.0：すべて 0 の音声の潜在もそのまま送る。`all_zero_audio` のない古い H3cApp には、送る前に断る（`unsupported_version`）。

### 試験

- C：`make test` で失敗なし。Swift：364 件（失敗 0）。ノード：63 件（スキップ 2）。

### CLI（M5・24GB）

| 項目 | 結果 |
|---|---|
| P2A の潜在の音声だけを 0 にして denoise 0.6 | 出力の音声の潜在は、静止画をエンコードしたときの無音の潜在（P25I）とバイト一致。MP4 の音は平均 −91.0 dB、最大 −78.3 dB（元の音のままなら −38.2 dB） |
| 音声が 0 でない潜在から denoise 0.6 | `.h3lt` と RGB が P2-4 の結果とバイト一致（変更なし） |

### 実機（M5・24GB、このブランチのアプリ、試験プロジェクト）

ノードのクライアントを ComfyUI と同じ読み込み方で使い、猫の行と P2-2 の潜在で、8 ステップ・seed 7 にした。終了後に元のプロジェクトを開き直した。

| 項目 | 結果 |
|---|---|
| `capabilities` | `denoise.all_zero_audio` が `silence` |
| Latent from Conditioning の経路（P2-2 の映像・音声 0・denoise 0.6） | 送る前に「音は無音になる」と記録。出力の音声の潜在は無音の潜在とバイト一致。映像は音のある潜在からの P2-4 の結果と違う（DiT は音と映像を一緒に見るため） |
| Video from Conditioning（同じ潜在） | MP4 の音は平均 −91.0 dB、最大 −78.3 dB。`.h3lt` の音声は無音の潜在とバイト一致 |
| すべて 0 の潜在（Empty MiniMax H3 AV Latent の形）・denoise 1 | MP4 の音は平均 −91.0 dB（変更前は −25.9 dB のうなり） |

## Phase 3：常駐の測定（2026-12-26、キット 15）

### 方法

- 計算方式ごとに 3 本の動画を作って測った。
  - 1 本目：保持を解放してから、猫のプロンプト（seed 1）。
  - 2 本目：村のプロンプト（seed 1）。プロンプトを変えた。
  - 3 本目：村のプロンプト（seed 2）。seed だけを変えた。
- 条件は MiniMax-H3 GGUF、672×384・2 秒・8 ステップ、JSON のプロンプトのジョブ（内蔵 32B を使う）。
- 測った値：
  - 段階：`/api/status` の段階を 0.25 秒ごとに読んだ。
  - メモリ：H3cApp の phys_footprint を、ジョブ中の最大と、終わったあとの保持量で見た。
- 保持あり：測定用の環境変数 `H3CAPP_EXPERIMENT_CACHE=dit,decoder`（14ab89c）で、準備済みの DiT と映像デコーダもジョブのあいだ保持した。
- 道具は `kit15/tools/kit15_measure.py`。結果は `~/H3cApp-models/issue19-run/macstudio-kit15` と `out/kit15_m5`。

### Mac Studio（M4 Max 128 GB）

1 本の時間（秒）：

| 計算方式 | 保持 | 猫 seed 1 | 村 seed 1 | 村 seed 2 | 最大のメモリ | 終わったあとの保持 |
|---|---|---|---|---|---|---|
| SSD ストリーミング | なし | 106.1 | 108.4 | 104.1 | 約 10 GiB | 0.4〜0.6 GiB |
| SSD ストリーミング | あり | 105.7 | 106.7 | 102.6 | 13.6 GiB | 12.6 GiB |
| 常駐 | なし | 108.2 | 110.7 | 105.7 | 約 40 GiB | 0.6 GiB |
| 常駐 | あり | 106.8 | 111.0 | 101.1 | 48.1 GiB | 46.6 GiB |

段階の時間（秒、保持なし）：

| 段階 | SSD ストリーミング | 常駐 |
|---|---|---|
| 文章エンコーダ（読み込み＋計算） | 3.9 | 3.8〜3.9 |
| DiT のコアの読み込み | 0.6〜0.7 | 2.3〜2.8 |
| ノイズ除去 | 75〜78 | 75〜78 |
| 映像デコーダの読み込みと復号 | 22.3〜22.4 | 22.6〜23.3 |
| MP4 | 2.1〜2.3 | 2.3〜2.4 |

- 計算方式「常駐」は画面で選べた。12 本とも完了した。
  - SSD ストリーミングより速くはならなかった。
  - コアの読み込みは 2.3〜2.8 秒で、128 GB ではモデルのファイルがページキャッシュに載っているので短い。
- DiT とデコーダの保持で速くなったのは、seed だけを変えた 3 本目だけ。SSD ストリーミングで 1.5 秒、常駐で 4.6 秒。
  - プロンプトを変えた 2 本目は、DiT の照合が外れて変わらない。
  - 映像デコーダの読み込みそのものは約 1 秒。保持すると復号の仕方が変わり、時間は `encode` の段階に移る。
- ログには、保持の外れと当たりが想定どおりに出た。
  - 外れ：`prepared DiT cache miss; model retained`・`video VAE cache miss; decoder retained`。
  - 当たり（3 本目）：`prepared DiT cache hit`。
- スワップは測定の前から 2006 MB のまま。ComfyUI はアイドル（0.84 GiB）。

### M5 24 GB（int8 キャッシュ、1 秒）

| 保持 | 猫 seed 1 | 村 seed 1 | 村 seed 2 | 最大のメモリ | 終わったあとの保持 |
|---|---|---|---|---|---|
| なし | 62.5 | 63.7 | 57.0 | 4.4〜5.4 GiB | 0.8〜0.9 GiB |
| あり | 62.5 | 62.4 | 54.2 | 最大 7.8 GiB | 4.7 GiB |

### 分かったこと

- ジョブの中でモデルの読み込みにかかる時間は、どの機械と計算方式でも数秒しかない。文章エンコーダ約 4〜7 秒、DiT のコア 0.6〜4.5 秒、デコーダ約 1〜3 秒。
  - 1 本の大半はノイズ除去（約 7 割）と復号（約 2 割）で、どちらも常駐では減らない。
- 今ある保持（準備済みの DiT と映像デコーダ）で減るのは、seed だけを変えたときの 1.5〜4.6 秒（1〜4 %）。
  - そのために、ジョブのあいだ保持するメモリが増える：SSD ストリーミングで 12.6 GiB、常駐で 46.6 GiB、M5 で 4.7 GiB。
- 重み（コア）をプロンプトと切り離して保持しても、省けるのは毎回の 0.6〜2.8 秒（M5 は 4.5 秒）まで。


## Phase 3：モデルの保持を選べる設定（2026-12-26）

### 変更

- 全体設定 > 生成に「モデルの保持」の「動画モデルを読み込んだままにする」を足した。既定はオフ。
  - オンのとき、生成のあと準備済みの DiT・映像デコーダ・AdaLN の予定表を次の 1 本まで保持する。
  - メモリが 64 GB 未満の Mac では選べない（スイッチが灰色、説明に「このMacのメモリ（24GB）では選べません」）。
  - 計算方式「常駐」では、96 GB 未満なら映像デコーダだけを保持する（DiT の保持は 46.6 GiB のため）。
  - 保持できるのは 1 つのエンジンだけ。生成を始めたウィンドウ以外のエンジンの保持を先に解放する。画像の生成と拡大の前にも解放する。設定をオフにしたときと `POST /api/cache/clear` でも解放する。
- 測定用の環境変数 `H3CAPP_EXPERIMENT_CACHE`（14ab89c）は取り除いた。
- DiT の照合（`h3_prepared_key`）に、生成ごとに環境から渡るファイルなどを足した。
  - int8 注意キャッシュのファイル（パス・大きさ・更新時刻）と `H3_INT8_STREAM_MLP`。
  - AdaLN の近似のファイル。
  - Flex 以外の LoRA のファイルの大きさと更新時刻。
- API：`GET /api/capabilities` の `cache.keep_models_loaded` と `GET /api/cache` の `keep_models_loaded` に、選べるか・オンか・何を保持するかを出す。`kept_between_generations` も設定に合わせて変わる。設定は API からは変えない。
- 設定の解説のページ（日英）と API の説明（日英）に書いた。

### 試験

- C：照合の試験を `h3_text_rows_tests` に足した（int8 キャッシュ・ストリーミング・作り直したキャッシュ・AdaLN の近似・同名で差し替えた LoRA・LoRA の強さで照合が変わる）。215 件が通った。
- Swift：`ModelResidencyTests`（64 GB の境、96 GB の境、オフ、API の表示）を足した。

### 実機（M5・24GB）

- 基準だけを 16 GB に下げた試験用のアプリで、設定をオンにして試験プロジェクトで 1 秒の動画を作った（int8 キャッシュ、村のプロンプト）。

| 動画 | 時間（秒） | 保持 | 終わったあとの保持 |
|---|---|---|---|
| A：seed 2（最初） | 64.1 | DiT・デコーダ | 4.8 GiB |
| B：seed 2 をもう一度（保持を使う） | 55.0 | DiT・デコーダ | 4.87 GiB |
| C：seed 3（保持を使う） | 54.2 | DiT・デコーダ | 4.84 GiB |
| 解放（`POST /api/cache/clear`）のあと | — | なし | 0.88 GiB |
| D：seed 3（解放のあと、最初から） | 64.2 | DiT・デコーダ | 4.88 GiB |

- B と A、C と D の潜在（.h3lt）は同じバイト列だった。保持した DiT を使い回しても、最初から作ったときと同じ動画になる。
  - B・C では、文章エンコーダ・DiT のコアの読み込み・AdaLN の段階がなかった。D と比べて約 10 秒短い（このうち文章エンコーダの約 6 秒は、保持なしでもプロンプトの条件の保持で省ける）。
- 本来の基準（64 GB）のアプリでは：
  - 全体設定のスイッチは灰色で、押しても設定の値は書かれなかった。
  - API は `"available": false, "enabled": false, "keeps": "nothing"`、`kept_between_generations` は今までどおり。
- 結果：`~/H3cApp-models/issue19-run/out/residency_m5`（rows.json、設定画面）。道具は `residency_m5.py`。

- M5 で、同じ試験用のアプリでキット 16 の道具を通した（1 秒、int8 キャッシュ）。拡大（標準・1.5 倍）のあと保持は 4.8 GiB から 0.85 GiB に、画像の生成のあと 4.87 GiB から 0.82 GiB に下がった（`out/kit16_m5`）。

### Mac Studio（M4 Max 128 GB、キット 16）

本来のアプリ（6ddeab2）で、672×384・2 秒・8 ステップ・村のプロンプト。

- 設定の画面：スイッチは押せた（灰色でなく、メモリ不足の説明も出ない）。API は、オフで `"enabled": false, "keeps": "nothing"`、オンで `"enabled": true, "keeps": "prepared_dit and video_decoder"`。

| 計算方式 | A：seed 2 | B：seed 2 をもう一度 | C：seed 3 | D：解放のあと seed 3 | 終わったあとの保持 | 解放のあと |
|---|---|---|---|---|---|---|
| SSD ストリーミング | 105.9 | 99.6 | 99.7 | 104.8 | 12.7 GiB（最大 13.4） | 0.15 GiB |
| 常駐 | 107.1 | 98.6 | 99.5 | 108.2 | 46.8 GiB（最大 47.4） | 0.54 GiB |

（秒）

- どちらの計算方式でも、B と A、C と D の潜在は同じバイト列だった。SSD ストリーミングと常駐の潜在も同じだった。
- B・C では、文章エンコーダと DiT のコアの読み込みの段階がなく、A・D より 5〜9 秒短い。ログは B・C が準備済みの DiT と映像デコーダの `cache hit`、A・D が `miss` と `retained`。
- 解放：
  - 拡大（常駐で保持しているとき、標準・1.5 倍）のあと、DiT もデコーダも外れ、保持は 0.55 GiB。
  - スイッチをオフにすると、DiT もデコーダも外れ（12.73 GiB → 0.55 GiB）、API は `"enabled": false` に戻った。
  - 画像の生成の前の解放は、画像のモデルが登録されていない（409）ため確かめられなかった（M5 では確かめた）。
- 計算方式を常駐から SSD ストリーミングに替えると、保持した DiT は作り直し（`miss`・`retained`）、映像デコーダは使い回した（`hit`）。
- 気づいた点：全体設定のウインドウが狭く、タブがツールバーの » に隠れて見つけにくい（この変更の前からのこと。M5 でも同じ）。タブをウインドウの上に並べる表示（grouped）にし、M5 で日本語と英語の 6 つのタブが 1 列に出ることを確かめた。道具が書く拡大の時間（2.0 秒）は待ち方のためで、実際は約 6 秒。
- 結果：`~/H3cApp-models/issue19-run/macstudio-kit16`。

### 未確認

- 64 GB 以上の Mac での画像の生成の前の解放（M5 の試験用のアプリでは確かめた）。
- 64〜95 GB の Mac（計算方式「常駐」で映像デコーダだけを保持する場合）の実機。
