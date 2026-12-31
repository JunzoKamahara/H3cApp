# H3cApp ローカルAPIリファレンス

[English](API.md) | [日本語](API.ja.md)

同じMac上のスクリプトなどからH3cAppを操作する開発者向けの仕様です。H3cApp本体を起動して利用します。インストールは[README](../README.ja.md)をご覧ください。

## API

**APIは初めはオフです**（v0.10.0から）。使うときは**H3cApp > 全体設定…**
（⌥⌘,）の「API」タブで「**APIを使う**」をオンにします。オンにするとすぐに
受け付けを始め、その設定は次の起動にも引き継がれます。オフにすると
サーバーを閉じ、トークンのファイルも消します。オフのあいだはポートを
開かず、どの要求にも応答しません。

APIをオンにしている`H3cApp.app`が起動している間、`http://127.0.0.1:8420`でプレーンな
JSON APIを提供します — 生のPOSIXソケットで実装されており
（[HTTPServer.swift](../native/H3Spike/Sources/H3cApp/HTTPServer.swift)参照）、
Network.frameworkやサードパーティ製サーバーは使っていません。別プロセスの
起動・停止も不要です。このAPIは、アプリの主となる`GenerationViewModel`/
エンジンのインスタンス（最初のウィンドウが表示するもの）を操作します
（[AppModels.swift](../native/H3Spike/Sources/H3cApp/AppModels.swift)、
[GenerationViewModel+API.swift](../native/H3Spike/Sources/H3cApp/GenerationViewModel+API.swift)参照）。
アプリが起動していれば、ウィンドウをすべて閉じても受け付けます。ウィンドウを
閉じるとそのプロジェクトも閉じるので、必要なら`POST /api/project/open`で
開いてください。ジョブは常に1つだけで、そのインスタンスを表示している
ウィンドウと共有されます — 生成ボタンを押すのと`POST /api/generate`は同じ枠を
奪い合い、負けた方には明確な`409`が返ります。

別のオリジンのWebページからのPOSTリクエストには`403`が返ります: ブラウザが
付ける`Origin`ヘッダーが`http://127.0.0.1:8420`・`http://localhost:8420`
以外のもの、または`Sec-Fetch-Site: cross-site`/`same-site`を持つリクエストは
拒否されるので、閲覧中のサイトがアプリを操作することはできません。スクリプト
や`curl`はどちらのヘッダーも送らないので影響を受けません。`GET`リクエストは
従来どおり応答します。

`Host`ヘッダーが`localhost`かIPアドレス（ポートは問いません）以外の名前の
リクエストには`403`（`host_not_allowed`）が返ります — DNSリバインディングで
Webページから操作されるのを防ぐためです（自分のドメイン名を127.0.0.1に向けた
ページも、`Host`にはそのドメイン名を送ります）。curlやスクリプト用ライブラリは
URLから`Host`を設定するので、`http://127.0.0.1:8420`・`http://[::1]:8420`・
`http://localhost:8420`でそのまま使えます。全体設定 > APIの「APIを使える
追加ホスト」に登録した名前とポート（TailscaleのMagicDNS名やリバースプロキシの
名前）も、すべてのエンドポイントで使えます。名前とポートの完全一致で、
ワイルドカードは使えません（TLSのプロキシ経由の`https://<名前>/`のように
ポートを書かないURLは`Host`にポートが付かないので、443か80で登録します）。
トークンは引き続き必要で、上の`Origin`の決まりもそのままです。アップロードには
もっと厳しい決まりがあります（「画像のアップロード」）。

リクエストにはすべて、アプリのAPIトークンを`Authorization: Bearer <トークン>`
として付けてください。付いていない、または違うトークンのリクエストには、
`GET`も含めてどのエンドポイントも`401`を返します。`127.0.0.1`には自分だけで
なく、そのMacのすべてのアカウント・すべてのプロセスから接続でき、APIは
プロンプト・パス・結果を読み出し、あなたの権限でファイルを書き込めるため、
トークンで自分だけが使えるようにしています。トークンはアプリが起動する
たびに新しく作られ、自分のアカウントだけが読めるファイル（モード`0600`）
`~/Library/Application Support/H3cApp/api-token`に書き込まれます。アプリを
終了すると（メニューからでも、`kill`などのSIGTERMでも。クラッシュや強制終了のときは除く）このファイルは削除されます。
ただし、ほかの機器からAPIを使えるようにしているあいだ（下記）は、トークンとそのファイルは次の起動にも引き継がれます。
**APIを使う**をオフにすると、どちらの場合もファイルは削除され、次にオンにしたときは新しいトークンになります。
トークンを控えておかず、スクリプトを始めるたびにこのファイルを読んでください。
**H3cApp > 全体設定…**（⌥⌘,）には、アドレスとトークンがコピー用のボタン
（curlの例も）とともに表示され、**作り直す…**でトークンをすぐに作り直せます。トークンをコマンド
ラインやURLに書かないでください。そのMacの他のアカウントは`ps`で
すべてのプロセスのコマンドラインを読めます。curlでは下の例のように
ヘッダーを標準入力から渡します（`printf`はシェルの組み込みコマンドなので
`ps`には出ません）。他の言語のスクリプトでは、ファイルを読んで
ヘッダーをコードの中で設定してください。

| メソッド | パス | 内容 |
|---|---|---|
| `POST` | `/api/generate` | ジョブを開始。JSONボディで現在のドラフトを完全に置き換えます（下記参照）。開始できれば`202`、リクエスト不正なら`400`、ジョブ実行中なら`409`（H3cApp Prompt Helper のローカルの LLM が GPU を使っているあいだも`409`。下の「GPU の共有」）。v0.15.2以降、JSONでの要求に対する`409`には理由を示す`code`が付く場合があります。動画（`from_form`を含む）と静止画で、生成中は`generation_running`、取り込み・キャッシュ作成・拡大などの作業中は`busy`です。動画では、モデルの読み込み中は`model_loading`（待って再試行）、未選択は`model_not_selected`（追加または選択が必要）、読み込み失敗は`model_load_failed`（理由は`error`）も返します。旧版では動画モデルの準備ができていないときも「a generation is already running」と返すことがありました。静止画モデルのエラーは専用の文言で返し、`code`が付かないことがあります。`202`の返事には`job_id`（`GET /api/jobs/{id}`で追える）と`state`が入る。本文に`client_request_id`（1〜128文字の依頼側のID）を付けると、同じIDで同じ本文（キーの順は問わない）を送り直したときは新しい生成を始めず、同じジョブを`200`と`"duplicate": true`で返す（返事が届かなかったときに安全に送り直せる）。同じIDで違う本文は`409`。指定したLoRA（`from_form`ならオンのLoRA）のファイルの情報をアプリがまだ読み込み中なら、読み終わるまで応答を待つ（`validate`・`draft`も同じ）。その間にプロジェクト・モデル・フォームが変わったときは始めず`409`（`validate`は`valid:false`）。本文が `multipart/form-data` なら、ほかで作った文章の条件と、任意で始めにする潜在を受け取る（下の「外部で作った文章条件（ComfyUI）」「潜在から作り直す」）。 |
| `GET` | `/api/status` | エンジン/ジョブの状態、進捗割合、フェーズ/ステージ文言、エラーメッセージ、結果が用意できているか。複数本の生成やつなげて生成の間は、`batch`に`index`・`total`・`chained`と、全体の`elapsed_seconds`・`estimated_remaining_seconds`（今の1本の見積りに、残りの本数分の見積りをこれまでの実際の速さで補正して足したもの）が入る。最上位の`estimated_remaining_seconds`は今の1本の値。`generation_kind`はパネルがつくるもの（`video`か`image`）、`generating_image`は実行中の生成が画像かどうか、`form`はフォームが持っている入力で、動画側の`prompt`・`creation_method`・`image_input_mode`・`first_frame`・`last_frame`・`references`（パス）と、`image`の下に画像側の`prompt`・`size`・`width`・`height`・`count`・`references`（画像の編集で使う参照のパス。プロンプトで呼ぶ順。プロンプトだけからつくるときは空）、`plan`（その編集に必要な量の見積もり。フォームが計算し終えるまでと、参照が無いときは`null`。`verdict`は`ok`・`tight`・`too_large`、ほかに`text_tokens`・`vision_tokens`・`text_token_limit`・`dit_tokens`・`dit_reference_tokens`・`peak_bytes`・`memory_bytes`・`peak_stage`）が入る。 `form_revision`はフォームの版（`POST /api/draft`の`expected_form_revision`に使う）。`job_id`はいま動いているAPIのジョブ（無ければ`null`）。 |
| `POST` | `/api/cancel` | 実行中のジョブがあれば中止。本文に`{"job_id": "…"}`を付けると、**そのジョブが実行中のときだけ**中止する（無いIDは`404`、終わったジョブや、ほかの生成が動いているときは`409`で何も止めない）。 |
| `GET` | `/api/jobs` | `POST /api/generate`が受け付けたジョブの記録（新しい順、`limit`で件数、既定50）と`active_job`。`?client_request_id=…`でそのIDのジョブ1件（無ければ`404`）。記録は最後の200件を`~/Library/Application Support/H3cApp/api-jobs.json`に保ち、アプリを起動し直しても残る。 |
| `GET` | `/api/jobs/{id}` | 1件のジョブ: `job_id`、`client_request_id`、`kind`、`state`（`accepted`・`running`・`completed`・`failed`・`cancelled`・`interrupted`）、`message`、`project_path`、時刻（`created_at`・`started_at`・`finished_at`）、`cancel_requested`、`outputs`（そのジョブでプロジェクトに増えたファイル: `file`・`path`・`joined_clips`）、`result`（見せる1本: つなげて生成ならつないだ動画、ほかは最後の1本）。実行中は `progress`：`fraction`（0〜1、画面の進捗バー）、`stage`、`detail`（ステップなど）、`elapsed_seconds`、`remaining_seconds`（見積もりが出るまでnull）。走っていたジョブはアプリが終わると`interrupted`になる（同じ`client_request_id`は、そのジョブを返し続ける。生成し直すなら新しいIDで）。 |
| `GET` | `/api/jobs/{id}/result` | ジョブの結果のファイルそのもの（上の `result`：MP4、画像ならPNG。`text_encode` のジョブなら行、`"output": "latent"` や `encode_video` のジョブなら潜在で、どちらも safetensors）。ほかの機械のクライアント向け。ジョブが完了するまでは `409` `job_not_completed`、結果がなければ `404` `no_result`、ファイルが移動・削除された、またはプロジェクトを開いていない実行で次の結果に置き換わったあとは `410` `result_gone`。行と潜在（メモリに、それぞれ新しい8件まで、合わせて行は96 MiB・潜在は192 MiBまで置く）は、新しいものに押し出されたあとや H3cApp を終了したあとも `410`。`Content-Length` と `Content-Disposition`（ファイル名）付きで送る。 |
| `POST` | `/api/validate` | `POST /api/generate`と同じ動画の本文（`count`も）を、生成せずに検査する。本文の読み取りは`generate`と同じコードで行い、フォーム自身の検査（プロンプト、入力、テキストエンコーダ、続き、カスタムクリップ、LoRAのファイル、pi-H3のステップ数など）を通したあと、**フォームとLoRAの設定を元に戻す**。何も変えず、何も始めない。いつも`200`で、`valid`（`true`/`false`）、`problems`（理由の配列）、`warnings`（生成はできるが知らせておくこと: `{"code", "message"}`の配列。なければ空。`valid`には影響しない。今は`pika_low_resolution`（Pika-H3-FlexのLoRAで、公式の480pのサイズより小さい）だけ）、読み取りで断られたときは`status`（400など）と`error`（`warnings`はなし）、`normalized`（読み取ったあとのフォーム。プロジェクトが保存するドラフトと同じ形）、`memory`（見積もりが済んでいれば`verdict`・`peak_bytes`・`memory_bytes`、まだなら`"unchecked"`。`codecopsd`では`counts: "upper_bound"`、`needs_mask`（圧縮前の見積もりでは大きすぎ、参照を読んでから判断する）、`reference_share`、`limited_speedup`も）、`form_revision`を返す。画像（`"kind": "image"`）と`from_form`はまだ受けない。 |
| `POST` | `/api/draft` | 同じ動画の本文を、生成を始めずにフォームへ入れる（ウィンドウで確かめてから生成ボタンを押すため）。`expected_form_revision`（`GET /api/status`の`form_revision`）を付けると、フォームがその後に変わっていたら`409`で何も変えない。本文が読み取りで断られたときも、フォームとLoRAの設定は元のまま（`400`）。生成中は`409`。受け付けると`{"ok": true, "problems", "form", "form_revision"}`（`problems`はフォームの検査の注意で、入れることは妨げない）。 |
| `GET` | `/api/capabilities` | このアプリとモデルに頼めること: `api_version`（4）、`jobs`（`client_request_id`・同じ要求の重複・ジョブを指定した中止・状態の一覧）、アプリの版とビルド、主なエンドポイント、`validate`・`draft`の対象、動画の秒数・カスタムクリップの秒数・ステップ数・本数の範囲、このMacのカスタムサイズの上限（`custom_size`: `max_pixels`・`side`）、`gguf_int8_stream`（`setting`はアプリの設定、`fl2va`・`ref2va`は使用中のモデルのTransformerが対応するか、`needs`、`experimental`）、使用中の動画モデル（名前、`family`、ステップ、**標準のテキストエンコーダ（Qwen3-VL-32B）を実際に持つか**）、画像モデル（P-H3-Imageか、軽量のテキストエンコーダを使えるか）、テキストエンコーダごとの`ready`・`available`（標準は使用中のモデルが持つか）・`can`（文章から、最初・最後の画像、画像の参照、RefMod、参照の動画・音声、続き、つなげて生成、カスタムクリップ、音声の指定のそれぞれ）、`codecopsd`（`available`・`profile_version`・`mask_algorithm`・`adapter`・必要なもの・使えない組み合わせ・画像の編集で使えるかの`image_edits`）。 `pika_flex`は、使用中のモデルでPika-H3-Flexを使えるか、FL2VA用のファイルが登録済みか、ステップ数、使える入力、併用できないもの。`models`（`fl2va`・`ref2va`）に、それぞれのファイルが登録済みかと、使える入力。`uploads`は、画像をアップロードできるか（`enabled`。このMacでアップロードを止めているときと、画像デコーダーのないビルドでは`false`）、フォームの欄の名前、`ref_prefix`（`upload:`）、受け付ける形式、上限と時間制限、保管のしかた（`stored_content_type`の`image/png`、`max_stored_bytes`、`normalization_profile`の`png-rgba8-v1`、`max_concurrent_decodes`）、`fields`に`upload:`を書ける欄（下の「画像のアップロード」）。これは準備の状態で、その要求で生成できるかは`POST /api/validate`で確かめる。 |
| `POST` | `/api/uploads` | PNG・JPEG・WebPの画像1枚を`multipart/form-data`（`file`という名前の部分1つ）で受け取り、その画素を新しいPNGとして24時間保管する。リクエストでは`upload:<upload_id>`と書いて使う。このMacのパスを書けない、ほかの機器のクライアント向け（下の「画像のアップロード」）。`201`で`upload_id`、`ref`、`content_type`、`width`、`height`、送られたファイルの`bytes`と`sha256`、保管したPNGの`stored_content_type`・`stored_bytes`・`stored_sha256`、`normalization_profile`、`expires_at`、`expires_in`を返す。 |
| `DELETE` | `/api/uploads/{upload_id}` | 期限前にアップロードを削除する。`204`。知らない・期限切れ・削除済みは`404`、ジョブが読んでいるあいだは`409`、upload_idでないパスは`400`。プロジェクトに作ったコピーは残る。 |
| `POST` | `/api/encode/text` | H3自身のテキストエンコーダで、プロンプトだけをエンコードする（JSON の `{"prompt"}`）。ほかは何もしない。`202` で `job_id`（`kind` は `text_encode`）。その行（`POST /api/generate` に文章の条件として送るファイル）は `GET /api/jobs/{id}/result` で受け取る（下の「プロンプトだけをエンコードする」）。 |
| `POST` | `/api/decode` | 潜在（`multipart/form-data` の `latent` パート。アプリのもの、または同じ形の ComfyUI の MiniMax H3 の潜在）を、今開いているプロジェクトの MP4 に復号する。`202` で `job_id`（`kind` は `decode`）（下の「潜在で止める・潜在だけを復号する」）。 |
| `POST` | `/api/encode/video` | 音つきの動画や、静止画としての画像を、アプリ自身の VAE で潜在にエンコードする（`multipart/form-data` の `media` か `frames` のパート）。プロジェクトには何も入れない。`202` で `job_id`（`kind` は `encode_video`）、潜在は `GET /api/jobs/{id}/result` で受け取る（下の「映像・画像から潜在を作る」）。 |
| `GET` | `/api/cache` | エンジンが生成の間に保持しているもの（直前のエンコード、トークン精錬の出力、AdaLN の予定表、準備済みの DiT と動画デコーダを残しているか）と、「動画モデルを読み込んだままにする」の設定（`keep_models_loaded`。変えられるのはアプリでだけ）（下の「エンジンが生成の間に保持しているもの」）。 |
| `POST` | `/api/cache/clear` | 何も動いていないときに、`GET /api/cache` に出るものを解放する。`200` で `"cleared": true` と `freed_counted_bytes`。生成・バッチ・int8 キャッシュの作成中は `409` `busy`。モデル・LoRA・アップロード・int8 キャッシュのファイルには触れない。 |
| `GET` | `/api/result/video` | 現在の結果を`video/mp4`としてストリーミング。結果が無いか、次のジョブの`generate()`呼び出しで削除された後は`404`。 |
| `GET` | `/api/result/image` | プレビューに表示しているプロジェクトの画像を`image/png`で返す。表示していなければ`404`。 |
| `GET` | `/api/preview` | 実行中の生成の途中の様子（全体設定 > 生成 > 途中の様子）を `image/png` で返す。最新の1枚。まだ無いときと、途中の様子がオフのときは `404`。 |
| `POST` | `/api/preview/settings` | `{"enabled": true \| false}` で途中の様子をオン・オフする。オンにすると、小さなデコーダ（22.7 MB）が無ければダウンロードする。`enabled`・`decoder_ready`・`available`、ダウンロード中や失敗のあとは `downloading` か `download_error`、絵があれば `step` と `steps` を返す。真偽値の `enabled` が無ければ `400`。状態（`GET /api/status`）の `denoise_preview` にも同じものが入る。 |
| `GET` | `/api/models` | 登録済みH3モデルディレクトリ一覧（id・名前・パス・アクティブかどうか）。 |
| `GET` | `/api/models/detail` | `?id=<モデルのid>`：モデル管理の詳細と同じ、そのモデルの中身。`name`・`path`・`total_bytes`・`family`（`h3` か `hyperflow`）・`steps`（使えるステップ数、または `{"min", "max"}`）・`sections`（`title`・`note`・`rows`：`title`・`status`・`lines`）。知らないidは `400`。 |
| `POST` | `/api/models/add` | `{"path", "name"?}` でモデルのフォルダ（`FL2VA` を持つもの）を登録する。モデル管理の「フォルダを追加…」と同じ。`{"id"}` を返す。`FL2VA` が無いフォルダは `400`。 |
| `POST` | `/api/models/select` | `{"id"}` のモデルを使うモデルにする。知らないidは `400`、生成中は `409`。 |
| `POST` | `/api/models/remove` | `{"id", "delete_files"?, "dry_run"?}` でモデルの登録を外し、その生成用のキャッシュを消す。`"delete_files": true` なら、リクエストから消してよいファイルをゴミ箱にも移す（[GGUF](GGUF.ja.md#api)）。`targets`・`caches`・`freed_bytes`・`cache_bytes`・`shared_bytes`・`shared_files`・`refused`・`text_encoder_dependents` を返し（`dry_run` ならそこまで）、そのあと `ok` と `failed`。生成中と、使っているモデルは `409`。 |
| `POST` | `/api/models/import` | GGUFのファイル（とComfyUIのint8形式のDiT）をモデルとして取り込む：`files` か `folder`、`base_model` か `base_path`、`name`、`ref2va`、`without_text_encoder`、取り込みウィザードの確認だけなら `dry_run`（何も書かない）。`id`・`path`・`items`・`notes` を返す。[GGUF](GGUF.ja.md#api) を参照。生成中は `409`。 |
| `GET` | `/api/models/import/downloads` | `?kind=dit\|ref2va\|textEncoder\|vision\|shared`（と、名前かURLの `repo`）：取り込みウィザードがその部品に出すダウンロードの候補。`repo`・`destination`・`choices`（`title`・`files`・`bytes`・`verified`・`unsupported`）。一覧を返すだけ。ほかのサイトのWebページから送られたら `403`、一覧を取れなければ `502`。 |
| `POST` | `/api/models/add_ref2va` | `{"id", "file"?, "dry_run"?}` でRef2VAの無いモデルにRef2VAを足す。モデル管理の「Ref2VAを追加…」と同じ。GGUFから作ったモデルなら `file` にRef2VAのDiTのGGUFを渡し、残りはそのFL2VAから複製する。公式モデルのRef2VAはモデル管理からのみダウンロードでき、ここでは `dry_run` で計画（`downloads`・`download_bytes`・`clones`・`clone_bytes`）だけを返す。すでにRef2VAがあれば `409`。 |
| `GET` | `/api/image-models` | 登録済みの画像モデルのフォルダ（id・名前・パス・使用中か）。画像モデルのフォルダは`transformer/`（MiniMax H3 ImageのDiT）、`vae/`（画像VAEと`config.json`）、`tokenizer/`を持つ。`text_encoder/`（動画モデルと同じもの）は、無ければ登録済みの動画モデルの`FL2VA/text_encoder`を読む。`setup`はアプリ自身がダウンロードするモデルの状態: `phase`（`idle`・`listing`・`downloading`・`copying the text encoder`・`verifying`・`done`・`failed: ...`）、`location`（モデルのフォルダを作る場所）、`directory`（そのフォルダ）、`installed`、`verified`（すべての重みのSHA-256が固定した版と一致）、`repo`、`revision`、`license`、`license_url`、`download_bytes`、ダウンロード中は`downloaded_bytes`／`total_bytes`、`text_encoder`（`own`: モデルのフォルダにある、`shared`: 動画モデルのものをそのまま読む、`needs_choice`: 選んであった動画モデルのものが見つからず、登録済みの動画モデルのものは同じ内容（ファイル全体のSHA-256が一致）と確かめられていないので、選び直すまで読まない、`missing`: 読めるものがない）、`text_encoder_directory`（読むフォルダ。無ければ`null`）、`text_encoder_video_model`（選んである動画モデルのフォルダ。モデルのフォルダの`H3IMAGE_TEXT_ENCODER.json`に、そのテキストエンコーダの各ファイルの大きさ・先頭1MiBのSHA-256・ファイル全体のSHA-256と一緒に記録する。それが見つからない間は、ファイル全体のSHA-256が同じと分かっているほかの登録済み動画モデルのものだけを読む。選んでいなければ`null`）。`phase`には`comparing the text encoder`（共用に切り替える前の照合）と`reading the text encoder`（選んだ動画モデルのテキストエンコーダを全部読んでSHA-256を記録している）もある。 |
| `POST` | `/api/image-models/add` | `{"path", "name"?}` 画像モデルのフォルダを登録して使用中にする。フォルダが画像モデルでなければ（部品が足りない、transformerが動画モデル）理由付きの`400`。一覧を返す。 |
| `POST` | `/api/image-models/setup` | `{"confirm_license": true}` 導入画面のボタンと同じ処理を始める。Comfy-Org/MiniMax-H3-Imageの固定した版からMiniMax H3 ImageのDiTとVAEをダウンロードし（約22GB、再開可）、MiniMaxAI/MiniMax-H3-ImageからVAEの設定・トークナイザ・ライセンス本文を取得し、導入済みの動画モデルのテキストエンコーダを使えるようにし（動画モデルと同じボリュームならクローンを作る。別のボリュームなら複製せず、その動画モデルを記録して、そのまま読む）、各ファイルのSHA-256を照合し（一致しないファイルは削除して名前を返す）、記録を重みの隣に書き、モデルを登録する。確認がなければ`400`（MiniMax-H3-Image Community License Agreementが適用される。動画モデルとは別の契約で、EU・英国・韓国・米国ではモデルも生成した画像も使えない）。実行中は`409`。先に動画モデルの導入が必要。`"location"`（省略可）は、モデルのフォルダを作る場所（ほかのディスクなど。導入画面の「保存する場所」）で、`null`ならアプリの標準の場所に戻す。今の場所にすでにモデルのファイルがある場合（先に導入画面で削除する）と、フォルダがない・書き込めない場合は、理由付きの`400`。一覧を返すので、`GET /api/image-models`の`setup.phase`を見て完了を待つ。 |
| `POST` | `/api/image-models/setup/cancel` | 導入を止める（実行中でなければ`409`）。ダウンロードは続きから再開できる。 |
| `POST` | `/api/image-models/share-text-encoder` | `{"video_model"?}` MiniMax H3 Imageのテキストエンコーダを動画モデルと共用にする（導入画面の「動画モデルと共用にする…」）。モデルのフォルダにある複製と、同じファイル（名前・大きさ・先頭1MiB）を持つ登録済みの動画モデルのものを、バックグラウンドで全部読んでSHA-256を比べ（`phase`が`comparing the text encoder`）、一致したら複製を削除して動画モデルのものを読むようにする。一致しなければ何も変えず、`phase`が`failed: ...`になる。終われば`phase`は`idle`。複製が容量を占めていない（クローン）か、同じものを持つ動画モデルがなければ`409`。前の切り替えが残した`text_encoder.removing`が、その記録と一致しないまま残っているときも`409`（アプリは記録と一致するものしか削除・復元しない）。すでに動画モデルのものを読んでいる（または`needs_choice`の）モデルでは、`video_model`（登録済みの動画モデルのフォルダ）でどの動画モデルのものを読むかを選ぶ（登録されていない、テキストエンコーダがないなら`400`）。そのファイルをバックグラウンドで全部読んでから記録する（`phase`が`reading the text encoder`。読んだことのあるファイルはすぐ終わる）。中身の違うものを選ぶと、同じシードでも画像が変わる。導入中と、どのウィンドウでも画像の生成中は`409`。照合・記録の間は画像を生成できない。一覧を返す。 |
| `GET` | `/api/refmods` | RefModの一覧（モデル管理のRefMod）。各ファイルの`id`・`name`・`path`と、ヘッダから`format_version`・`bundle`・`file_name`・`members`（`index`、`kind`はimage/video/audio、`mode`はfull/compressed、`latent_t`/`latent_h`/`latent_w`、`tokens`、`name`、`source`、`pool`、`optimize_steps`、`supported`）。ファイルを読み込み中は`null`、読めないときは`error`も。 |
| `POST` | `/api/refmods/extract` | `{"path", "name"?, "mode"?, "resolution_cap"?, "latent_frames"?, "max_seconds"?}` 画像・動画・音声のファイルからFullのRefModをRefModフォルダに作る。`mode`は`full`だけ（`compressed`は`400`。H3cAppは圧縮のRefModを作らなくなった。読み込みはできる）、`resolution_cap`は短辺の上限ピクセル（省略時1024）、`latent_frames`は動画から使うコマ数（省略時16）、`max_seconds`は使う音声の秒数（省略時15）。`"path"`の代わりに`"paths": [...]`で2〜32枚の静止画を1つのRefModにまとめる（上流の"stack"。1枚が潜在の1コマになり順に並ぶ。`resolution_cap`の省略時は512。1枚目が画面の大きさを決め、ほかはそれを覆うよう拡大縮小して中央を切り取る）。書く前に`202`で`{"output"}`（できるファイル）を返す。ほかを作成中は`409`。生成が走っていればエンジンの待ち行列でその後に始まり、`GET /api/status`の`refmod_extracting`・`refmod_extract_phase`・`refmod_extract_progress`（その段階の0〜1）・`refmod_extract_name`で進み具合、`message`で結果が分かる。 |
| `POST` | `/api/refmods/extract/cancel` | 作成中のRefModを止める（なければ`409`）。 |
| `GET` | `/api/loras` | 登録済みLoRAファイル一覧（id・名前・パス・強さ・推奨ステップ数・オンかどうか、モデル管理で設定したステップの進め方`sampler`と`audio_shift`、ファイルの説明による推奨`recommended_sampling`。ファイルを読み込み中は`null`）。 `pika_flex`は、公式のPika-H3-FlexのファイルかをSHA-256で見分けた結果。ほかのLoRAは`null`、ファイルを調べている間は`{"state": "checking"}`、分かれば`{"state": "identified", "model": "fl2va"か"ref2va", "precision", "supported", "steps"}`。 |
| `GET` | `/api/upscalers` | 拡大の方法の一覧：`id`・`label`・`available`・`min_scale`・`max_scale`（`scale`に指定できる範囲。動画によってはさらに小さくなる）と、選べないときの`reason`（このMacでは使えない、モデルが入っていない）、生成・キャッシュ作成・取り込みの間だけ待たせるときの`busy_reason`。`swiftVR`にはさらに`model_directory`・`model_installed`（元の重みがあるか）・`original_removed`（変換したあとで元の重みを削除したか）・`cache`（動かすときに読む変換済み`.h3vc`、無ければnull）・`license_accepted`・`setup`（`idle`／`listing`／`downloading`／`verifying`／`converting n/30`／`failed: …`／`done`）と、固定した取得元：`revision`（ダウンロードを固定しているH-oliday/SwiftVRのrevision。モデルカードが重みをApache License 2.0と宣言していた最後のもの）・`declared_license`・`verified`（ここにあるファイルをそのrevisionとSHA-256で照合済みか）・`verified_at`。ダウンロード（約20GB）と変換はアプリ側（動画を拡大 → モデルを準備…、またはモデル管理 → 拡大モデル）か`POST /api/upscalers/swiftVR/setup`で始める。 |
| `POST` | `/api/upscalers/swiftVR/setup` | `{"confirm_license": true}`で、準備の画面のボタンと同じ流れを始める：固定したrevisionの一覧を取り、足りないファイルをダウンロードし、各ファイルのSHA-256をそのrevisionと照合し（違うファイルは削除して`setup`に名前を出す）、ライセンス本文と記録を重みの隣に保存し、このMac用に変換する。`{"ok", "setup"}`を返す。確認なしは400（アプリが示すライセンスの説明を読んだことの代わり）、すでに動いているとき、または最初の変換の前で生成・キャッシュ作成・取り込みがGPUを使っているときは409。進み具合は`GET /api/upscalers`の`setup`で追える。 |
| `POST` | `/api/upscalers/swiftVR/remove-original` | 変換したあとで、ダウンロードした元の重み（約20GB）を削除します。変換したキャッシュは残り、SwiftVRはそのまま使えます。`{"ok", "freed_bytes", "cache"}`を返します。元の重みが無いとき、このMac用にまだ変換していないとき、準備の最中は409。変換し直すには、もう一度ダウンロードが必要です。 |
| `POST` | `/api/upscalers/seedVR2/setup` | `{"confirm_license": true}`で、mlx-community/SeedVR2-3B-mlx-int8の固定したrevisionの一覧を取り、足りないファイル（約4.7GB、中断しても続きから）をダウンロードし、各ファイルのSHA-256をそのrevisionと照合し（違うファイルは削除して`setup`に名前を出す）、Apache License 2.0の本文と記録を重みの隣に保存します。変換はありません（エンジンがそのファイルを読みます）。`{"ok", "setup"}`を返し、確認なしは400、すでに動いているときは409。`seedVR2`と`seedVR2Video`については`GET /api/upscalers`が`model_directory`・`model_installed`・`license_accepted`・`setup`・`revision`・`declared_license`・`verified`・`verified_at`を返し、`seedVR2Video`はさらに動画の切り方`window_frames`（17）・`overlap_frames`（5）・`blend`（`hann`）を返します。 |
| `POST` | `/api/upscalers/openH3/setup` | `{"confirm_license": true}`で、Efficient-Large-Model/Open-H3-Regenerate-2Kの固定したrevisionの一覧を取り、足りないファイル（結合LoRA FP32 約12.5GB、潜在アップスケーラ 691MB、ライセンス等。中断しても続きから。LoRAフォルダにLightX2V Turbo v1.2の同じ版が無ければそれも1.4GB）をダウンロードし、各ファイルのSHA-256をそのrevisionと照合し（違うファイルは削除して`setup`に名前を出す）、結合LoRAから精緻化の部分（ランク0〜383）だけをBF16で取り出して（`extracting`、約4.2GB）結合ファイルを削除し、記録を保存します。`{"ok", "setup"}`を返し、確認なしは400、すでに動いているときは409。`openH3`については`GET /api/upscalers`が`model_directory`・`model_installed`・`license_accepted`・`setup`（`extracting`を含む）・`revision`・`declared_license`（MiniMax H3 Community License）・`verified`・`verified_at`・`turbo`（使うTurboのパス）・`max_pixels`を返します。 `GET /api/upscalers`の`openH3`には、選べる強さの`strengths`（`id`・`label`・`sigmas`）と`default_strength`も入る。 |
| `GET` | `/api/text-encoders` | 動画をつくるテキストエンコーダの一覧：`standard`（H3に付属のQwen3-VL-32B。モデルのフォルダにあるもの）と軽量のもの（`qwen3vl-4b`, `qwen3vl-4b-4layer`, `qwen3vl-2b`, `qwen3.5-9b`, `qwen3.5-9b-mlx4`。どれも続きの生成、つなげて生成、音声の指定は使えない。最初・最後の画像と参照画像は読め、RefModも使える（参照の動画・音声は使えない）。MiniMax H3 Imageの参照画像にも使える）。各項目は`id`・`label`・`ready`・`selected`・`takes_images`・`text_to_video_only`（その逆）、軽量のものはさらに`download_bytes`・`missing_bytes`・`components`（`repo`・`revision`・`directory`・`present`・`verified`・`bytes`：固定したrevisionで取るリポジトリ）。上の階層は`selected`・`directory`（置き場所）・`setup`（`idle`／`listing`／`downloading`／`verifying`／`failed: …`／`done`）・`setup_id`・`license_accepted`・`license_notice`。 |
| `POST` | `/api/text-encoders/setup` | `{"id", "confirm_license": true}`で、その軽量エンコーダについて準備の画面のボタンと同じ流れを始める：固定したrevisionの一覧を取り、足りないファイルをダウンロードし（中断しても続きから）、各ファイルのSHA-256をアプリの記録と照合し（違うファイルは削除して`setup`に名前を出す）、記録を隣に保存する。`{"ok", "setup"}`を返す。ほかの`id`や確認なしは400、準備の最中は409。進み具合は`GET /api/text-encoders`の`setup`で追える。 |
| `GET` | `/api/project` | 開いているプロジェクト（名前・パス・`untitled`（ウィンドウの無題のプロジェクト。保存するまで Application Support/H3cApp/UntitledProjects に置かれる。0.9以前のものは Untitled のまま）・本数・動画一覧（ファイル・シード・完成日時・生成時間・`continued_from`・`can_continue`、つないだ動画なら`joined_clips`・`planned_clips`。`source_image`は、最初の画像にしたプロジェクトの画像の`asset_id`。`model`は、その動画を作ったモデルの`name`と`id`（`GET /api/models`と同じ。記録するようになる前の動画と、ファイルから取り込んだ動画にはない。動画の横の記録（`.json`）には、モデルのフォルダの名前と、取り込んだモデルなら各部分の元のファイルも入る）。`weight_source`は、そのジョブでDiTの重みをどこから読んだか（`resident`・`ssdBF16`・`attentionCache`・`ggufInt8`・`comfyInt8`。記録するようになる前の動画、潜在から復号した動画、ファイルから取り込んだ動画にはない。これら以外の名前が入ることもある）。つないだ動画でクリップごとに違えば`mixed`で、`clip_weight_sources`につないだ順の各クリップのものが入る。Open-H3で描き直した動画は、描き直したときのもの。参照を圧縮して作った動画は`codecopsd`に、`dit_sequence`・`text_rows`の前後と、参照ごとの`index`・`dit_total`・`dit_kept`））。画像は`images`に並ぶ（ファイル・パス・`asset_id`・`width`・`height`・完成日時・ファイルから取り込んだものは`imported_from`・`has_latent`、生成したものは`seed`・`prompt`・生成時間。編集でつくったものは`references`に、もとにした画像が順に入る: `file`、`source_image`（その画像にあたるプロジェクトの画像の`asset_id`）、エンコードした大きさの`width`・`height`、`used_latent`）。`importing_images`は取り込み中か、`displayed_image`はプレビューに出ている画像。 |
| `POST` | `/api/project/new` | `{"name", "directory"?}` 今のフォームからプロジェクトを作って開く（既定の場所は`~/Movies/H3cApp`）。 |
| `POST` | `/api/project/open` | `{"path"}` プロジェクトのフォルダを開く。フォームは保存時の状態になる。 |
| `POST` | `/api/project/close` | 閉じる。ウィンドウは新しい無題のプロジェクトで続く（`{"ok": true, "untitled": true}`）。動画も画像もない無題のプロジェクトは削除される。 |
| `POST` | `/api/project/save` | `{"name", "directory"?}` 開いている無題のプロジェクトに名前を付ける。フォルダが動画・記録・潜在ファイルごと `directory/name`（既定の directory は `~/Movies/H3cApp`）に移り、プロジェクトがその名前になる。移動を待ってプロジェクトを返す。名前のあるプロジェクトや既にあるフォルダには `400`、生成・拡大・取り込み・書き出し・ほかの移動の間は `409`。 |
| `POST` | `/api/project/move-video` | `{"video", "project"}` その動画をプロジェクトのフォルダ `project` に移す。記録と潜在ファイル、つなげて生成した動画ならもとの動画のフォルダ（`chains/<名前>`）も一緒に移り、記録が使う入力ファイルは移動先の `references` にコピーされる。移動先で使われている名前には `-2`、`-3`… が付く。移動を待って `{"ok", "project", "video"}`（移動先での名前）を返す。理由付きの `400`（プロジェクトでない、同じプロジェクト）、ファイルの書き込み中は `409`。 |
| `POST` | `/api/project/restore` | `{"video"}` その動画のリクエストをシード固定でフォームに戻す。 |
| `POST` | `/api/project/use-as-reference` | `{"video"}` その動画を参照動画としてフォームに追加する。 |
| `POST` | `/api/project/delete-video` | `{"video"}` 動画と記録をゴミ箱に移す。 |
| `POST` | `/api/project/join` | `{"video"}` その動画で終わる続きの連なりを、引き継いだ部分のクロスフェードでプロジェクトの`<名前>_joined.mp4`（記録つき）につなぎ、終わったら`{"path", "clips"}`を返す。 |
| `POST` | `/api/project/upscale-video` | `{"video", "upscaler"?, "scale"?, "strength"?}` そのプロジェクトの動画を拡大した動画（2倍なら`<名前>_x2.mp4`、音声とメタデータはそのまま）をつくる。`scale`は小数第2位までの数値で省略時は2。下限はAIの方法が1（等倍。大きさを変えずに描き直す）、`standard`と`metalFX`が1.1で、上限はその2つが8、ほかの方法が4で、動画によっては一辺4096ピクセル・GPUメモリ・Open-H3の上限1344×768でさらに小さくなり、超えると使える範囲つきの`400`。`upscaler`は`standard`（省略時。大きさの×2と同じ高品質な拡大）、`metalFX`（MetalFXの拡大）、`realESRGANGeneral`・`realESRGANAnime`（Real-ESRGANのAI超解像、アプリに同梱）、`swiftVR`（SwiftVRの一段AI動画超解像。重みを入れて変換してあるときだけ。docs/plans/UPSCALE_PLAN.ja.md 参照）、または`swiftVRFourX`（同じモデルに4倍で復元させ、大きいフレームは重なりを持たせたタイルで処理して、選んだ倍率に縮める。質感が穏やかで元に忠実、時間は約5倍）、`seedVR2`（SeedVR2-3Bで1フレームずつ。最も細部を描き、最も遅い。重みが入っているときだけ。試験的）、`seedVR2Video`（同じモデルに17フレームの窓で動画として描き起こさせ、窓どうしは5フレームを重ねてクロスフェード。ちらつきが減り、時間は約2倍、24GBのMacでは1920×1088まで。試験的）、`openH3`（Open-H3 再生成：その動画の潜在を広げてH3自身が2〜3ステップで描き直す。描き直しの強さは`strength`で`light`（省略時、σ 0.4）、`medium`（σ 0.7）、`strong`（σ 0.909、配布元の手順）から選び、ほかの方法に指定すると`400`。大きさはH3の上限1344×768までに丸められ、潜在ファイルのある生成した動画だけ。`GET /api/upscalers`の`model_installed`が真のときだけ。対象外の動画や倍率、不正な`strength`は`400`。H3本体が未読込、または使用中のモデルや計算方式が再生成に対応しない場合は`409`。ComfyUIのint8直接読み込みでは`code`が`unsupported_combination`、必要なint8キャッシュがなければ`attention_cache_missing`。試験的）。拡大する前に`{"video"}`（付く名前）を返す。一辺が4096ピクセルを超えるときは`400`、ほかの拡大中は`409`。`GET /api/status`（と`GET /api/project`）の`upscaling_video`・`upscale_progress`（0〜1）・`message`で進み具合と結果が分かる。`swiftVR`・`seedVR2`・`seedVR2Video`は、生成・キャッシュ作成・取り込みの間は`409`（GPUを独占するため）。 |
| `POST` | `/api/upscale-file` | `{"path", "output", "upscaler"?, "scale"?}` どの動画ファイルでも、拡大して`output`（`.mp4`のパス）に書き出す。拡大の方法と倍率は上と同じ。`output`の隣の隠しファイルに書き出し、終わってから置き換えるので、拡大に失敗したり中止したりしても、既にある`output`はそのまま残る。`output`が入力そのもの（`..`やシンボリックリンク、ハードリンクでの別名も含む）なら`400`。別のサイトのWebページから送られたもの（別の`Origin`、または`Sec-Fetch-Site: cross-site`/`same-site`）には`403`を返す。スクリプトや`curl`は影響を受けない。`409`は上と同じ。すぐに返り、進み具合と結果は上と同じく分かる。 |
| `POST` | `/api/upscale/cancel` | 実行中の拡大を止める。書きかけのファイルは消す。実行中でなければ`409`。 |
| `POST` | `/api/project/import-video` | `{"path", "size_profile"?, "carry_frames"?, "crop_position"?}` ほかで作った動画の続きをつくるため、その動画を、動画の大きさに近い大きさ（`size_profile`が`"current"`なら今の大きさ、大きさの名前ならその大きさ）と24fpsに変換してプロジェクトに取り込み、フォームをその続きにする。`carry_frames`は引き継ぐコマ数（22・39・56、省略時22）。`crop_position`（`[x, y]`、それぞれ0〜1、省略時`[0.5, 0.5]`）は、縦横比が違うときに残す部分の位置（`[0, 0.5]`で左端）。取り込む前に`{"video"}`（付く名前）を返し、変換が終わると`GET /api/project`に並んで`continue_from`に使える。 |
| `POST` | `/api/kind` | `{"kind": "video" \| "image"}` パネルがつくるものを切り替える。プロンプトと設定は動画と画像で別々に保たれる。 |
| `POST` | `/api/project/import-image` | `{"path"}` または `{"paths": [...]}` 画像ファイルを、開いているプロジェクトの画像として取り込む（プロジェクトの`images/`。開いていなければ無題のプロジェクトを始める）。PNGはそのまま、ほかの形式は向きを正してPNGに変換し、元のメタデータを引き継ぐ。それぞれに取り込み元のファイル名を書いた記録が付き、AI生成の印は付けない。すぐに`{"ok", "count"}`を返し、取り込みが終わると`GET /api/project`に並ぶ（実行中は`importing_images`、読めなかったファイルは`message`）。 |
| `POST` | `/api/project/show-image` | `{"image"}` その画像（`GET /api/project`の`images`にあるファイル名）をプレビューに表示する。 |
| `POST` | `/api/window/show` | `{"panel"}`で、ウィンドウの上にシートを出す。`"advanced_settings"`（詳細設定。`"section"`にタブ、`"basic"`（基本）・`"speed"`（速さ）・`"lora"`（追加モデル））か`"model_manager"`（モデル管理。`"section"`に`"models"`・`"images"`・`"loras"`・`"refmods"`・`"upscalers"`）。`"text_encoder_setup"`（テキストエンコーダの準備。`"section"`に`GET /api/text-encoders`の軽量のもの）か`"model_download"`（モデルのダウンロード。`"section"`に`GET /api/text-encoders`の軽量のものを渡すと、標準のテキストエンコーダを入れず、それを選んだ状態で開く）。`"none"`でシートを閉じる。ウィンドウを撮影するスクリプト用。 |
| `POST` | `/api/project/use-image` | `{"image", "as"}` その画像を動画のフォームに渡す。生成は始めない。`"as": "first_frame"`で最初の画像にする（動画のプロンプトが空なら画像のプロンプトを入れる）、`"last_frame"`で最後の画像にする、`"reference"`で参照画像に追加する（使用中のモデルにRef2VAがなければ応答に`warning`が付く）。パネルは動画に切り替わり、画像はほかの入力と同じくプロジェクトの`references`へ、記録と一緒にコピーされる。画像の編集に使う場合は、`"edit"`でその画像を画像フォームのただ1枚の参照にし（大きさは画像に合わせる。画像のプロンプトが空なら`Edit <Picture 1>. `を入れる）、`"edit_reference"`で画像フォームの参照に追加する。パネルは画像に切り替わる。 |
| `POST` | `/api/project/delete-image` | `{"image"}` 画像と記録、潜在ファイルをゴミ箱に移動する。 |
| `POST` | `/api/project/upscale-image` | `{"image", "method"?, "factor"?, "strength"?}` 高解像度化: その画像を大きくした新しい画像をプロジェクトにつくる。`method`は`redraw`（省略時。使用中の画像モデルで描き直す。画像の生成として進み、`GET /api/status`の`generating_image`と途中の様子で分かる）か、`standard`・`metalFX`・`realESRGANGeneral`・`realESRGANAnime`・`swiftVR`・`swiftVRFourX`・`seedVR2`（拡大として進み、`GET /api/project`の`upscaling_video`・`upscale_progress`で分かる。`POST /api/upscale/cancel`で止まる）。`factor`は1〜8（省略時2。描き直しは約8メガピクセルまで、ほかは一辺4096ピクセルまで）、`strength`は描き直しの`gentle`・`standard`（省略時）・`strong`。始めると`202`、始められないときは理由付きの`400`か`409`。新しい画像の記録には`upscaledFrom`・`upscaler`・`upscaleFactor`（描き直しは`upscaleStrength`も）が入る。 |
| `POST` | `/api/project/move-image` | `{"image", "project"}` その画像を、記録と潜在ファイルごとプロジェクトのフォルダ`project`へ移す（同じ名前があれば`-2`、`-3`…が付く）。移動を待って`{"ok", "project", "image"}`を返す。失敗は理由付きの`400`、ファイルの書き込み中は`409`。 |

`POST /api/generate`のボディフィールド（`prompt`以外はすべて省略可）:

| フィールド | 既定値 | 備考 |
|---|---|---|
| `prompt` | — | 必須。 |
| `size_profile` | `"square"` | プリセット`<形>-<大きさ>`（形は`square`・`landscape`・`portrait`、大きさは`small`・`medium`・`large`）。2倍に拡大した出力は末尾に`-x2`（例: `landscape-large-x2`は960×544を1920×1088に拡大）。または完成サイズを表す`custom-<幅>x<高さ>`／`custom-<幅>x<高さ>-x2`（32の倍数。`-x2`はその半分で生成するため64の倍数）。生成するサイズは60万ピクセル以下で1辺256〜1344。メモリ64GB以上のMac、またはメモリ24GB以上のM5で計算方式がint8キャッシュ（`compute_mode`が`attentionCache`）のときは、H3の公開時の上限768×1344（1,032,192ピクセル、例: `custom-1344x768`）まで使えます。いまの計算方式でのこのMacの上限は`/api/capabilities`の`video.custom_size`にあります。以前の名前`smallSquare`、`square`、`landscapeNative`、`landscapeUpscaled`、`portraitNative`、`portraitUpscaled`もそのまま使え、対応する小・中のプリセットを表します（[GenerationModels.swift](../native/H3Spike/Sources/H3cApp/GenerationModels.swift)の`SizeProfile`参照）。 |
| `seconds` | `5` | 1〜15。 |
| `steps` | `20`、またはオンにした最初のTurbo LoRAの推奨ステップ数。HyperFlow H3 Flash のモデルとPika-H3-FlexのLoRAでは `6` | 2〜40。使用中のモデルが HyperFlow H3 Flash（[GGUF](GGUF.ja.md#hyperflow-h3-flash)）のときは 4・6・8 だけで、LoRA、`quality` 以外の速度、1 以外の `reuse`、50 以外の `dit_layers`、`sampler: "renoise"`、3 以外の `audio_shift` には理由付きの `400` を返します。 |
| `reuse` | `2` | 1〜3。高速・最速ではこの値にかかわらず1で動く。 |
| `compute_mode` | このGPUでのアプリの既定値 | `attentionCache`、`resident`、`ssdStreaming`のいずれか。 |
| `gguf_int8_stream` | アプリの設定（詳細設定の計算方式int8キャッシュの「キャッシュファイルなしでint8を使う」。既定はオフ） | 試験的（v0.15.1から）。`true`は、int8キャッシュのファイルを読む代わりに、DiTのブロックのint8を使用中のモデルのファイルからとります。キャッシュファイルを作る必要がありません（[GGUF_INT8_STREAM.ja.md](perf/GGUF_INT8_STREAM.ja.md)）。GGUF（Q4_K・Q8_0）からは、ブロックを読むたびにGPUでint8を作ります。値はキャッシュと同じなので動画も同じです（24GBのM5で約0.4〜1.9%遅くなります）。ComfyUI形式のint8（ConvRot）のsafetensorsは、int8の値をそのまま使い、各線形層の入力を回転させます。キャッシュとは量子化のしかたが違うため、同じシードでも細部が変わります（24GBのM5で、時間とメモリはキャッシュとほぼ同じ）。LoRAやpi-H3とは併用できません。名前は、GGUFだけに対応していたときのままです。`false`はキャッシュファイルを読みます。`true`は、`compute_mode`が`attentionCache`で、入力が使うTransformer（FL2VA、参照があればRef2VA。つなげて生成では各クリップが使うTransformerで、どのクリップも使わないものは問わない）が通常のMiniMax-H3のどちらかの形式で、int8のTensor演算ができるGPUで、`dit_layers`が50で、ComfyUI形式ならLoRAがオフのときだけ使え、それ以外は`400`。ComfyUI形式はOpen-H3の再生成（RefinerとTurboのLoRAを加える）にも使えず、GGUFからの生成は参照補正（`codecopsd_correction`）とまだ併用できません。参照補正と併用すると、リクエストで直接読み込みを指定した場合は`400`、設定による場合は`409`。`/api/project/upscale-video`はこの項目を受け取らず、Open-H3とComfyUIの直接読み込みの競合は`409`です。つなげて生成で`true`を明示すると、実際に使うすべてのTransformerで直接読み込みが必要です。非対応のものがあれば`400`を返します。指定を省いてアプリの設定がオンのときは、直接読み込みに対応しないクリップだけキャッシュファイルを読みます。`false`でint8キャッシュを選んだときは全クリップがキャッシュファイルを読みます。各クリップの方式は開始前に固定します。設定によるLoRAとの競合や必要なキャッシュの不足は、1本目を始める前にクリップ番号とTransformer名を示して`409`を返します。動画の下書きには記録しませんが、動画の記録にはどう動いたかが残ります（`GET /api/project`の`weight_source`）。設定と、どのTransformerがどの形式で対応するか（`fl2va_source`・`ref2va_source`：`gguf`・`comfy_int8`・`null`）は`/api/capabilities`の`video.gguf_int8_stream`にあります。 |
| `speed_mode` | `"quality"` | `quality`、`fast`、`fastest`のいずれか（[速度モード](TECHNICAL.ja.md#速度モード)参照）。 |
| `dit_layers` | `50` | 35〜50。減らすと音声が壊れることがある。 |
| `dit_layer_order` | `"hyperflow"` | 層数が50未満のとき、どのブロックから省くか。`hyperflow`か`h3tiny`（[速度モード](TECHNICAL.ja.md#速度モード)参照）。HyperFlow H3 Flash のモデルでは`hyperflow`のみ。 |
| `fast_attention` | `false` | `true`で[高速モード](TECHNICAL.ja.md#高速モード試験的)（詳細設定の「注意の計算」の「高速（int8）」）。使えない環境では`400`。 |
| `sol_attention` | `false` | `true`で[Sol-Attn](TECHNICAL.ja.md#sol-attn試験的)（「注意の計算」の「Sol-Attn（疎）」）。`fast_attention`と同時には指定できない（`400`）。使えない環境では`400`。 |
| `codecopsd` | `false` | `true`で「参照を圧縮（実験的）」。参照の画像・動画をアプリ内で解析し、動きや細かい模様の少ない部分をDiTの計算から外す（標準のテキストエンコーダでは、読む量も減らす）。追加の重みは要らない。`reference_paths`に画像か動画が必要。RefMod、`continue_from`、つなげて生成、HyperFlow、Pika-H3-Flex、`sol_attention`、`speed_mode: "fastest"`、50未満の`dit_layers`とは`400`。動画の記録に残る（`draft.codecopsd`と、外した量の`codecopsdRun`）。 |
| `sol_tau` | `0.5` | Sol-Attnの間引きの強さ。`0.5`（やや速い）か`1.0`（速い）。 |
| `text_encoder` | `"standard"` | `standard`（H3に付属のもの）か、`GET /api/text-encoders`の軽量のもの（`qwen3vl-4b`, `qwen3vl-4b-4layer`, `qwen3vl-2b`, `qwen3.5-9b`, `qwen3.5-9b-mlx4`）。準備が済んでいて、そのエンコーダが読めるもの（`takes_images`）だけのときに使える（ほかは理由つきの`409`）。動画の記録に残る。 |
| `seed` | ランダム | 0〜18446744073709551615。数値か10進数の文字列（JSONの数値を倍精度で扱うクライアントでも、文字列なら大きなシードが丸められない）。 |
| `first_frame_path` / `last_frame_path` | なし | FL2VAのアンカー。`reference_paths`とは併用不可。`POST /api/uploads`で送った画像を`upload:<upload_id>`と書いて使える。 |
| `frame_latents` | `false` | `true`にすると、最初・最後の画像を再エンコードせず、その画像が生成されたときの潜在で条件付けする。対象は、このアプリで生成した画像（またはプロジェクトの`references`にあるその複製）で、大きさが動画の生成キャンバスとちょうど同じものだけ。ほかの画像は通常どおりエンコードする。VAEのエンコード（768×768で約6秒）を省けるが、最初のフレームが元の画像に近づくわけではない。試験的。 |
| `seconds` / `chained` / `chain_clip_seconds` | `5` / `false` / `7` | 1〜15秒は1回の生成で、16〜90秒（`"chained": true`なら15秒も）はつなげて生成（5秒か7秒の動画をつなぐ）で、つないだ動画1本をつくる。つなげて生成には、開いているプロジェクトと`count` 1が必要。 |
| `clip_prompts` | なし | つなげて生成のときだけ使う。文字列の配列で、1本目から順に、その動画で`prompt`の後ろに足す指示（空の文字列や足りない分は`prompt`だけでつくる）。 |
| `clip_references` | なし | 参照画像を使うつなげて生成のときだけ。true/falseの配列で、1本目から順に、その動画に参照画像を使うか（足りない分は使う）。 |
| `clips` | なし | カスタムクリップ。1本ずつのオブジェクトの配列で、`seconds`（3〜15、省略時7）、`prompt`（`prompt`の後ろに足す指示）、2本目からは`images`（`same`／`references`／`frames`）、`reference_paths`、`first_frame_path`（その画像から始めてカットでつなぐ）、`last_frame_path`、`audio`（`carry_on`／`file`／`none`）、`audio_path`、`audio_offset`。1本目はリクエスト自体の画像とリップシンクでつくる。開いているプロジェクトが必要。クリップの`first_frame_path`、`last_frame_path`、`reference_paths`にも`upload:<upload_id>`を書ける（`audio_path`は不可）。 |
| `continue_from` | なし | 続きを作る元の動画（`GET /api/project`のファイル名、開いているプロジェクトの動画）。最後の22コマとその音を引き継ぐ。同じ大きさが必要で、最初・最後の画像とは併用不可（参照画像は使える）。拡大した動画は、元の動画の大きさで続きをつくり、できた動画を同じ方法・倍率で拡大して、その続きになる拡大した動画もつくる（そのあいだは`GET /api/status`の`upscaling_video`が真）。つないだ長さとは併用不可。 |
| `forced_audio_path` / `forced_audio_offset` | なし / `0` | 音声に合わせる（リップシンク）。このファイルの音声（音声ファイル、または動画の音）を`forced_audio_offset`秒目から使い、生成のあいだ音として固定して、映像だけをそれに合わせてつくる。出来上がった動画の音は、この音声そのもの。どの作り方とも併用できる。 |
| `reference_paths` | `[]` | 順序付きのRef2VA参照。画像/動画/音声はパスごとに自動判定し、`.safetensors`のパスはRefMod（保存した参照の潜在。`GET /api/refmods`参照）。RefModは`{"path", "strength"?, "member"?}`のオブジェクトでも指定でき、`strength`は0より大きく1以下（省略時1）、`member`はバンドルのメンバー番号（0始まり。バンドルでは必須、単体ファイルでは省略時の`-1`）。動画は`{"path", "sound": true}`とすると、その動画の音も参照にする（省略時は使わない。音のない動画や、約2.4秒に満たない参照・出力では理由付きの`409`）。プロンプトでは、`sound`を付けた動画と音声ファイルを並べた順に`<Audio 1>`・`<Audio 2>`…と呼ぶ。音声パスを含める場合、画像か動画かRefModを最低1つ含める必要あり。画像は`upload:<upload_id>`とも書ける（文字列の要素、またはオブジェクトの`path`）。 |
| `loras` | `[]` | このジョブで重ねるLoRA。`GET /api/loras`の名前、または`{"name": ..., "strength": 0.8}`形式（強さは学習時の効き具合に対する倍率。省略するとそのLoRAの保存済みの強さ）。オブジェクトには`"sampler"`（`"auto"`・`"euler"`・`"renoise"`）と`"audio_shift"`（0は自動）も書け、強さと同じくそのLoRAの設定として保存される。`loras`を省略すると、ウィンドウ側でオンにしていてもこのジョブではLoRAなし扱いになる。 pi-H3のアダプタ（Lakonik/pi-H3の`pi_h3_*_dwd_adapter_int8_convrot.safetensors`、または`pi_h3_*_adapter/diffusion_pytorch_model.safetensors`。後者はフォルダの名前で一覧に出る）を重ねたときは、`steps`はそのアダプタ用のステップ数（2か4。一覧の推奨ステップ数で、ファイル名から入る）だけで、それ以外は生成を始める前に理由つきの`409`を返す。`speed_mode`と`reuse`は使われず、毎ステップを省略なしで計算し、動画の記録には`quality`とreuse 1が残る。 **Pika-H3-Flex**（`GET /api/loras`の`pika_flex`に出るファイル）は、ここに名前を書くと使われ、6ステップ・専用の時刻表・強さ1が自動で決まる（LoRAなしで時刻表だけを指定することはできない）。ファイルは用途ごとに別で、`fl2va`用は文章、最初の画像、最初と最後の画像、`ref2va`用は`reference_paths`の画像（9枚まで）と動画（3本まで。1本2〜15秒、合計15秒まで）を合わせて1件以上。音声は、音声ファイルと`"sound": true`の動画を合わせて3つまで加えられる（音声ファイルは1つ2〜15秒、合計15秒まで。使う音は全部で15秒まで。参照は全部で12件まで）。プロンプトでは、種類ごとに並べた順で`<Picture 1>`・`<Picture 2>`…、`<Video 1>`…、`<Audio 1>`…と呼ぶ。参照動画も参照音声も、つくる動画の長さまでの先頭部分だけを使う。用途が違うときや、`ref2va`用で参照がないときは、使うべきファイルを理由に示して、生成を始めない。ほかのLoRAとの併用、1以外の強さ、6以外の`steps`、`quality`以外の`speed_mode`、1以外の`reuse`、50以外の`dit_layers`、`auto`以外の`sampler`、0・3以外の`audio_shift`は、理由付きの`400`。用途の違うファイル、RefModの参照、10枚以上の画像、4本以上の動画、4つ以上の音、長さが範囲外の動画・音声、つなげる長さ、続きの生成、`forced_audio_path`は`409`。ファイルを調べている間も`409`（待って送り直す）。密なtime embeddingでAdaLNも補正するLoRA（Issue #13の8ステップTurbo v1.2）を軽量版（pruned）のTransformerで使うには、アプリを`H3_TIME_EMBEDDER`（そのモデルの完全版、またはその`time_embedder`だけのファイル。`tools/extract_time_embedder.py`）を付けて起動しておく必要があり、ないと始める前にTransformerを示して`409`。 |
| `sampler` / `audio_shift` | LoRAの設定に従う | [ステップの進め方と音声シフト](TECHNICAL.ja.md#ステップの進め方と音声シフト)を、このジョブだけ上書きする（`"auto"`・`"euler"`・`"renoise"`、0は自動）。比較テスト用。 |
| `lora_name` / `lora_scale` | なし | `loras`の旧・単一LoRA形式。`loras`を指定した場合は無視される。 |
| `count` | `1` | 1〜20。シードを変えて続けて生成する本数。2以上はプロジェクトを開いているときだけ。 |
| `from_form` | `false` | `true`でフォームの今の状態から生成する（`/api/project/restore`の後など）。併用できるのは`count`（と`kind`）だけ。 |
| `kind` | `"video"` | つくるもの。`"image"`は使用中の画像モデルで静止画をつくり、専用の小さな本文を取る: `prompt`（必須）、`image_size`（`<幅>x<高さ>`。それぞれ32の倍数で256〜4096。アプリの「カスタム…」と同じ範囲。または`square-standard`・`landscape-large`・`portrait-standard`・`square-xl`などのプリセット名。省略時はフォームの値）、`seed`、`count`（1〜20。1枚目が`seed`を使い、2枚目以降は乱数）。`references`を付けると画像の編集になる: 16枚までの画像の配列で、画像ファイルのフルパス、開いているプロジェクトの画像のファイル名（`GET /api/project`に並ぶ名前）、または`POST /api/uploads`で送った画像の`upload:<upload_id>`を並べる。プロンプトでは並べた順に`<Picture 1>`、`<Picture 2>`…と呼ぶ（例: `Edit <Picture 1>. Replace the cup with the bird from <Picture 2>. Keep everything else.`）。プロジェクトの外のファイルとアップロードした画像は、先にプロジェクトの`references`へコピーされる。画像の長辺は短辺の12.25倍まで。テキストエンコーダが受けるのは全部で16384トークンで、正方形の画像1枚が約1024トークンなので、正方形なら15枚まで。収まらない編集（トークン数か、このMacのメモリ）は、開始時に理由付きで断られる。`references`が無ければ、フォームに何が入っていてもプロンプトだけから画像をつくる。`reference_short_edge`（512〜2048、省略時1024）は、参照を画像モデル用にエンコードするときの短辺の上限。小さい画像は1024まで拡大する。2048にすると大きい画像の細部が残るが、時間は数倍になる。`reference_latents`（`true`/`false`、省略時`true`）は、参照がこのアプリで生成した画像で、そのままの大きさで使い、ファイルが生成時から変わっていない場合に、画像をエンコードせず保存してある潜在を使う。`false`ならすべての参照をエンコードする。`text_encoder`（省略時`standard`。動画モデルと共用するQwen3-VL-32B）で、MiniMax H3 Imageに`GET /api/text-encoders`の軽量のテキストエンコーダを使う（P-H3-Imageでは使えない）。`references`と組み合わせられるのは、画像を読める`qwen3.5-9b`と`qwen3.5-9b-mlx4`だけ。フォームの値（`GET /api/status`の`form.image.text_encoder`）と各画像の記録に残る。`codecopsd`（`true`/`false`、省略時`false`）で編集の参照を圧縮する（「参照を圧縮（実験的）」）。各画像の細かい模様の少ない部分をDiTの計算から外し、標準のテキストエンコーダでは読む量も減らす。MiniMax H3 Imageだけ（P-H3-Imageや`references`なしは`400`）。画像の記録（`draft.codecopsd`と`codecopsdRun`）に残り、`GET /api/project`の画像に`codecopsd`として並ぶ。画像は開いているプロジェクト（なければ無題のプロジェクトを始める）に記録と潜在ファイル付きで保存され、`GET /api/project`に並ぶ。画像モデルが登録されていなければ理由付きの`409`。`kind`を省略すると動画をつくり、パネルも動画に切り替わる。 |

範囲外の値や型の違う値（整数の項目に`true`、`"5"`、`2.5`など）は、使える
範囲を示した`400`になります。黙って範囲内に収めたり丸めたりはしません。

```sh
TOKEN_FILE="$HOME/Library/Application Support/H3cApp/api-token"

printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -X POST http://127.0.0.1:8420/api/generate -H @- -H "Content-Type: application/json" -d '{
  "prompt": "A red fox walks through fresh snow in a pine forest.",
  "size_profile": "square", "seconds": 5, "steps": 20
}'

printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" | curl -H @- http://127.0.0.1:8420/api/status
printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" | curl -H @- http://127.0.0.1:8420/api/result/video -o fox.mp4
```

標準入力はヘッダーに使うので、ファイルに入れたボディは`-d @ファイル名`で
送ります。

```sh
TOKEN_FILE="$HOME/Library/Application Support/H3cApp/api-token"
printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -X POST http://127.0.0.1:8420/api/generate -H @- -H "Content-Type: application/json" -d @request.json
```

### ほかの機器から使う

**全体設定 > 同じネットワークのほかの機器からAPIを使えるようにする**を
オンにしない限り、APIは`127.0.0.1`でしか受け付けません。オンにすると、
Macのネットワークのアドレス（`http://192.168.1.5:8420`や
`http://<名前>.local:8420`など、全体設定に表示されます）でも受け付けるので、
同じネットワークのほかのMacやスマートフォンから、同じトークンで使えます。
オンのあいだ、トークンはアプリを終了しても変わりません（ほかの機器は
トークンのファイルを読めないため）。オフに戻すとトークンは作り直されるので、
ほかの機器に渡したトークンは使えなくなります。macOSが一度、H3cAppが外部から
の接続を受け付けてよいか尋ねることがあります。

通信は暗号化されない素のHTTPです。同じネットワークの機器なら、行き来する
トークン・プロンプト・動画を読み取れます。自宅など信頼できるネットワーク
でだけ使ってください。それ以外の場所では、SSHのトンネル
（`ssh -L 8420:127.0.0.1:8420 <ユーザー名>@<Mac名>.local`、Mac側で
「リモートログイン」をオン）を使えば、APIは`127.0.0.1`のままで使えます。
リクエストの中のパスは、H3cAppが動いているMacの上のパスです。画像は
`POST /api/uploads`（下記）で送り、`upload:<upload_id>`と書いて使います。
ジョブが作ったファイルは`GET /api/jobs/{id}/result`で受け取れます。
1つの接続がリクエスト行とヘッダーを送り終えるまでの時間は10秒まで、同時に
扱う接続は32本までです。ふつうの（JSONの）本文は、途中で止まってよいのが
30秒まで、全体で120秒まで、大きさは1MiBまで（超えると`413`）です。
multipartの本文には、それぞれの上限があります（大きさは下の各節）。
アップロードする画像、文章の条件、潜在（`POST /api/uploads`、multipartの
`POST /api/generate`、`POST /api/decode`）は、途中で止まってよいのが20秒、
全体で120秒まで。`POST /api/encode/video` でエンコードするものは、30秒と
900秒（15分）までで、一度に1件ずつ受けます。

### 画像のアップロード

ほかの機器のクライアントはMacの上のファイルを指定できないので、先に画像を
1枚ずつ`POST /api/uploads`で送り、リクエストで画像を受け取る欄に
`upload:<upload_id>`（応答の`ref`）と書きます。

- `"kind": "image"`: `references`
- 動画（`POST /api/generate`、`/api/validate`、`/api/draft`）:
  `first_frame_path`、`last_frame_path`、`reference_paths`（文字列の要素、
  またはオブジェクトの`path`）と、`clips`の各要素の同じ欄

```sh
TOKEN_FILE="$HOME/Library/Application Support/H3cApp/api-token"

printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -X POST http://127.0.0.1:8420/api/uploads -H @- -F 'file=@cat.png;type=image/png'
# {"upload_id": "3f2a…", "ref": "upload:3f2a…", "content_type": "image/png", "width": 1024,
#  "height": 768, "bytes": 812345, "sha256": "…", "stored_content_type": "image/png",
#  "stored_bytes": 2310412, "stored_sha256": "…", "normalization_profile": "png-rgba8-v1",
#  "expires_at": "2026-12-23T09:00:00Z", "expires_in": 86400}

printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -X POST http://127.0.0.1:8420/api/generate -H @- -H "Content-Type: application/json" -d '{
  "kind": "image", "prompt": "Edit <Picture 1>. Make it a snowy night. Keep everything else.",
  "references": ["upload:3f2a…"]
}'
```

受け付けるもの:

- 1回に画像1枚。本文は`multipart/form-data`で、`file`という名前の部分を
  1つだけ（ファイル名は省略可）。終わりの境界の後ろには何も置けず、
  `Content-Transfer-Encoding`の付いた部分は断ります（`400`）。
  `Content-Length`が必要で（`411`）、`Transfer-Encoding: chunked`は
  受け付けません（`501`）。
- PNG・JPEG・WebP（非可逆・可逆、アルファの有無を問わない）の静止画1枚。
  形式はファイルの中身で判定し、部分の`Content-Type`
  （`application/octet-stream`以外）はそれと一致している必要があります。
  合わなければ`415`で、`code`は`unsupported_type`、`type_mismatch`、
  `animated_image`（アニメーションPNG・WebP）、`unreadable_image`の
  いずれか（途中で切れたファイルや構造の合わないファイルも
  `unreadable_image`。PNGはすべてのチャンクのCRCが正しくIENDまで揃って
  いること、JPEGは画像データが終わりまであること、WebPはRIFFの大きさまで
  ファイルがあり、形式にある並びのチャンクがそれをちょうど埋め、キャンバスが
  画像の大きさと一致すること。大きさの合ったチャンクの中で画像データが
  壊れている場合は見つけられず、アプリが同じファイルを読むときと同じく、
  読めたところまで描かれます）。
- 画像は32MiBまで（`413` `upload_too_large`。本文はそれより64KiBまで多く
  てよい）、33,554,432ピクセルまで（`413` `too_many_pixels`）、ヘッダーは
  16KiBまで（`431`）。
- 同時に受信するのは2件まで（`429` `upload_busy`）、保管するのは合計1GiBまで
  （`507` `upload_quota`。変換中の1件はそのうち160MiBを確保します）で、
  ディスクの空きも必要です（`507` `disk_full`）。
- `Host`ヘッダーは、このMacとAPIのポートを指している必要があります。
  `127.0.0.1`、`localhost`、`[::1]`と、ほかの機器からの接続を許可して
  いるときはこのMacの`<名前>.local`とアドレス。または全体設定 > APIの
  「APIを使える追加ホスト」に登録した名前とポート。それ以外は`403`
  `host_not_allowed`、無いか形の正しくない`Host`は`400` `bad_host`。
  `POST /api/uploads`と`DELETE /api/uploads/…`には、このより厳しい
  決まりが当てはまります。
- 本文の途中で止まってよいのは20秒まで、全体で120秒まで（`408`
  `upload_timeout`）。途中で切れたアップロードは何も残しません。
- トークンは本文を読む前にヘッダーで確かめるので、間違っていればすぐ`401`に
  なります。`Expect: 100-continue`には、ヘッダーを受け付けてから
  `100 Continue`を返します（ほかの`Expect`は`417`）。アップデートして
  再起動する準備中や、APIを止めているあいだは`503`（`unavailable`）。

保管のしかた:

- 送られたファイルを開くのは、H3cAppの画像デコーダーだけです。これは
  App Sandboxの中でほかの権限を持たない別のプロセスで、1枚ずつ処理します
  （順番を30秒より長く待つと`429` `decode_busy`、デコードが60秒を超えると
  `503` `decode_timeout`、デコーダーが失敗したり無かったりすると`503`
  `decoder_unavailable`）。アプリが自分で画像を読むときと同じく、原寸で、
  EXIFの向きを1回だけ適用し、sRGBにします。
- アプリはその画素を新しいPNG（RGBA・8ビット・sRGB。アルファは保ち、
  アルファのない画像は255）として保管し、送られたファイルのほかの情報
  （EXIF、カラープロファイル、サムネイル、テキスト）は残しません。生成では、
  送られたファイルから読むのとビット単位で同じモデル入力になります。上限は
  160MiB（`413` `normalized_too_large`）。送られたファイル自体は残しません。
- `defaults write dev.kamahara.h3c-app H3cApp.apiUploadsDisabled -bool YES`
  で、このMacでの新しいアップロードを止められます（`503`
  `uploads_unavailable`。保管済みのアップロードは使えます）。画像デコーダーの
  ないビルド（`swift run`）も受け付けません。`H3cApp.apiUploadsWebPDisabled`
  ではWebPだけを止められます（`415` `unsupported_type`。
  `allowed_content_types`からも外れます）。

保管期間と使われ方:

- アップロードは届いてから24時間保管し（`expires_at`。使っても延びません）、
  その後削除します。キャッシュのフォルダが消されたときも消えます。同じ
  ファイルを送り直すと別のアップロードになります。早く消すには
  `DELETE /api/uploads/{upload_id}`。
- 保管先は`~/Library/Caches/<バンドルID>/APIUploads-v2`で、自分の
  アカウントだけが読めます。以前の試作版のアップロード（`APIUploads`）は
  使いません（`404`）。リクエストでは、どちらのフォルダもどんな経路のパスでも
  指定できず（`400` `upload_path_not_allowed`。確かめられないパスは`400`
  `path_not_checkable`）、応答にも出ません。`GET /api/status`、
  `validate`の`normalized`、`draft`の`form`では`upload:<upload_id>`と
  表示します。フォルダの中での失敗は、パスを示さない`500`
  `upload_storage_failed`です。
- 結果がプロジェクトに入るとき（画像は常に。開いていなければ無題の
  プロジェクトを始めます。動画はプロジェクトを開いているとき）、生成を
  始める前にアップロードをプロジェクトの`references`フォルダへコピーし、
  ジョブ・フォーム・プロジェクトの記録はコピーを指します。アップロードが
  期限切れや削除になっても、プロジェクトはそのまま使えます。
- プロジェクトなしでつくる動画はアップロードそのものを読み、そのジョブが
  終わるまで（削除も期限切れもせず）保持します。そのあいだの`DELETE`は
  `409`です。
- 開いているプロジェクトへの`POST /api/draft`も、アップロードをそこへ
  コピーします。プロジェクトがなければフォームはアップロードを指すので、
  使えるのはアップロードの期限までです（その後フォームから生成すると`404`）。
  期限切れや削除の後も、フォームの中のアップロードは`upload:<upload_id>`と
  表示します。そのフォームからウィンドウで始めた生成も、走っているあいだは
  フォームのアップロードを保持します（`DELETE`は`409`）。調べて保持するのは
  その生成が読む入力（今の作り方の画像、画像では参照画像）だけで、別の作り方の
  ときに入れてフォームに残っているアップロードは、なくなっても生成を妨げません。
- `POST /api/validate`は何もコピーしません。使えないアップロードには
  `200`、`"valid": false`と、生成したときの`status`と`code`を返します。
- 知らない・期限切れ・削除済みのアップロードは`404` `upload_not_found`、
  `upload:`の後ろがupload_idでなければ`400` `malformed_upload_ref`、
  音声の欄（`forced_audio_path`、クリップの`audio_path`）に書くと`400`
  `upload_not_allowed`です。それ以外の場所（プロンプトなど）の`upload:`は
  ただの文字です。
- `client_request_id`付きのリクエストは送られたまま（`upload:`のまま）比べる
  ので、アップロードが消えた後の再送でも同じジョブ（`200`、
  `"duplicate": true`）が返ります。

### 外部で作った文章条件（ComfyUI）

ComfyUIのMiniMax H3テキストエンコーダのように、文章を自分でエンコードするクライアントは、その行を `POST /api/generate` に `multipart/form-data` で送れます（プロンプトなし）。H3cAppは自分のテキストエンコーダを使わず、入っていなくても動きます。何を受けるかは `GET /api/capabilities` の `external_conditioning` にあり、この項目がない版にはクライアントは送りません。`tools/comfyui/ComfyUI-H3cApp-Jobs` のComfyUIノードがこれを全部行います。

```sh
TOKEN_FILE="$HOME/Library/Application Support/H3cApp/api-token"

printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -X POST http://127.0.0.1:8420/api/generate -H @- \
    -F 'params={"seconds": 5, "size_profile": "square-medium", "seed": 7};type=application/json' \
    -F 'positive_conditioning=@rows.safetensors;type=application/octet-stream'
# 202 {"job_id": "…", "state": "running", "external_conditioning": {"sha256": "…", "rows": 35,
#      "source_profile": "qwen3-vl-32b-l50-pre-final-norm", …}, …}
```

- パートは2つを各1回、順序は自由：`params`（`application/json`、JSONオブジェクト、1 MiB以下）と `positive_conditioning`（`application/octet-stream` か `application/x-safetensors`）。3つ目に任意の `latent` を付けられます（[潜在から作り直す](#潜在から作り直す)）。未知・重複・欠落・空のパートは `400`、大きすぎれば `413`、型違いは `415`。`Content-Length` が必要で、本文は `max_body_bytes`（63,986,448バイト、約64 MB。最大の文章条件・最大の潜在・1 MiBの `params` と、その区切り）まで。同時に受けるのは2件（`429` `intake_busy`）で、ディスクには何も書きません。
- safetensors：`embedding` BF16 `[行数, 5120]`（1〜2,048行、有限値）、任意の `tags` U8 `[行数]`（すべて1＝文章のみ）、`__metadata__` は `format_version` `1`、`target_space` `minimax-h3-text-5120-pre-refiner`、`source_profile` `qwen3-vl-32b-l50-pre-final-norm`（Qwen3-VL-32Bの50層目の後・最終正規化の前＝H3自身の文章の行）、`modality` `text`。それ以外は受けません（`400` `invalid_conditioning`）。
- `params` が受けるのは `seconds`（1〜15、既定5）、`size_profile`（既定 `square`＝512×512）、`steps`（2〜40、既定20）、`seed`（既定は乱数、2^53を超えるなら10進の文字列）、`client_request_id`、`kind`（`video` のみ）、`count`（1のみ）。JSONの生成のキーで当てはまらないものは理由付きで断ります（`400` `unsupported_param`）：`prompt`、負条件・ガイダンス（エンジンにCFGがない）、生成元にする画像・動画・音声、続き・連結、`text_encoder`、`from_form`、速度の設定。それ以外は `unknown_param`。`params` で指定しないものは、JSONの生成で省略したときと同じです。
- `params` には、JSONの生成と同じ `gguf_int8_stream`（`true`・`false`。既定はアプリの設定）も書けます。`true` は、int8キャッシュのファイルを読む代わりに、使用中のモデルのFL2VAのファイルからint8をとります（GGUFなら動画は同じ、ComfyUI形式のint8のsafetensorsならそのまま使う）。このMacの計算方式がint8キャッシュでないときと、そのTransformerがどちらの形式でもないときは `400` `unsupported_param`。ComfyUI形式をこの方法で使うときに `loras` でpi-H3を指定すると `unsupported_combination`（`true`を送ったときは`400`、アプリの設定によるときは`409`）。`capabilities` の `external_conditioning.params.gguf_int8_stream` に、アプリの設定と `available`、`source`（`gguf`・`comfy_int8`・`null`）があります。書いたときは、重複の判定にも含めます。
- `params` ではpi-H3のアダプタを1つだけ指定できます：`"loras": ["<名前>"]`（`GET /api/loras` の名前、または `{"name"}`）。その登録の強さ・ステップの規則・音声のシフトで、すべてのステップを省略せずに計算します（ノイズ除去の再利用なし）。`steps` の既定はアダプタのステップ数（2か4。違えば `400`）。ほかのLoRA、2つ以上、`strength`・`sampler`・`audio_shift` は `400` `unsupported_param`、登録にない名前は `unknown_lora`。LoRAの登録は変えません。`capabilities` の `params.loras.adapters` に使えるアダプタが並びます。
- multipart形式で生成を依頼したとき、エンジンの準備ができていない場合は `503` `engine_not_ready` を返します。再試行の前に `GET /api/status` の `engine_state` を確認してください。動画モデルの状態を表す3種類のコードはJSON形式の要求に適用されます。
- 通常のMiniMax-H3のみ（`409` `unsupported_model`）、生成は一度に1件（`409` `busy`）。受け付ける前に生成を計画します（`400` `plan_failed`、`too_large`）。
- フォーム・プロンプト・LoRAは読みも変えもしません。動画は今開いているプロジェクトに保存し、その記録はプロンプトが空で `externalConditioning`（識別値・行数・出力元）を持ちます。行そのものは保存しません。ジョブ（`GET /api/jobs/{job_id}`）は `external_conditioning` を持ち、`completed` になると `result` と `outputs[].path` が入ります。`POST /api/cancel {"job_id"}` でも画面の停止でも `cancelled` になります。
- 同じ設定・同じ行で `client_request_id` を送り直すと同じジョブが返り（`200`、`"duplicate": true`）、内容が違えば `409` `client_request_id_conflict` です。

### プロンプトだけをエンコードする

`POST /api/encode/text` は、H3自身のテキストエンコーダ（モデルの `FL2VA/text_encoder` にあるQwen3-VL-32B）でプロンプトをエンコードするだけで、ほかは何もしません。結果は上の節で送るファイル、つまりそのプロンプトを画像なしで生成するときに読む行です。同じ設定・同じシードで送り返せば、プロンプトから生成したのと同じ動画になります。説明は `GET /api/capabilities` の `text_encode` にあります。

```sh
printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -X POST http://127.0.0.1:8420/api/encode/text -H @- \
    -H 'Content-Type: application/json' -d '{"prompt": "A cat plays with a ball of yarn."}'
# 202 {"job_id": "…", "kind": "text_encode", "state": "running", …}

# GET /api/jobs/$JOB_ID が completed になってから（JOB_ID は上の job_id）。
# -f：エラーの応答（それまでは 409）はファイルにしない
printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -f "http://127.0.0.1:8420/api/jobs/$JOB_ID/result" -H @- -o rows.safetensors
```

- 本文はJSON：`prompt`（必須。`POST /api/generate` と同じく前後の空白を除く）、`text_encoder`（`standard` のみ。軽量テキストエンコーダの行はまだ送り返せないため `400` `unsupported_param`）、`client_request_id`（同じ依頼なら同じジョブで `"duplicate": true`、違えば `409` `client_request_id_conflict`）。動画の設定は受けません（`400` `unknown_param`）：行はそれに左右されません。
- 通常のMiniMax-H3で、そのテキストエンコーダが入っていること（`409` `unsupported_model`、`no_text_encoder`）。ほかに何も動いていないこと（`409` `busy`。エンコード中に送った生成も同じ）。2,048トークンまで：それより長いプロンプトは、エンコーダを読み込む前にトークン数を添えて `failed` で終わります。
- ジョブ（`GET /api/jobs/{job_id}`）は、実行中は `progress.fraction`（エンコーダの層の進み）、`completed` になると `conditioning`（`sha256`、`rows`、`source_profile`、`target_space`、`format_version`）を持ちます。プロンプトも行もディスクには書きません。
- `GET /api/jobs/{job_id}/result` がファイルを返します（`application/x-safetensors`、`X-H3cApp-Rows` と `X-H3cApp-SHA256` 付き）：`embedding`、すべて1の `tags`、上の `__metadata__`（`source_profile` は `qwen3-vl-32b-l50-pre-final-norm`）。H3cAppは新しい8件（合わせて96 MiBまで）をメモリに置き、終了するまで持ちます。それより古いものや再起動前のものは `410` `result_gone`、`completed` の前は `409` です。
- `POST /api/cancel {"job_id"}` では、エンコーダはその回を最後まで走り（数秒）、ジョブは結果なしで `cancelled` になります。

### 潜在で止める・潜在だけを復号する

外部の文章条件からの生成は潜在で止められ、潜在だけを復号することもできます。ComfyUIのようなクライアントが、DiTとVAEの間で作業するためです。ファイルの形は `GET /api/capabilities` の `decode.format`（と `external_conditioning.params.output`）にあります。

```sh
printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -X POST http://127.0.0.1:8420/api/generate -H @- \
    -F 'params={"seconds": 5, "size_profile": "landscape-medium", "seed": 7, "output": "latent"};type=application/json' \
    -F 'positive_conditioning=@rows.safetensors;type=application/octet-stream'
# 202 {"job_id": "…", "kind": "latent", "state": "running", …}
# GET /api/jobs/$JOB_ID が completed になってから（JOB_ID は上の job_id）。
# -f：エラーの応答（それまでは 409）はファイルにしない。&&：この取得で
# 保存できたときだけ復号する（前に残ったファイルは送らない）
printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -f "http://127.0.0.1:8420/api/jobs/$JOB_ID/result" -H @- -o latents.safetensors &&
printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -X POST http://127.0.0.1:8420/api/decode -H @- \
    -F 'latent=@latents.safetensors;type=application/octet-stream'
# 202 {"job_id": "…", "kind": "decode", "state": "running", "latents": {"sha256": "…", "frames": 124, …}, …}
```

- ファイル：safetensorsで、`video_latent` F32 `[24, T, H, W]`、`audio_latent` F32 `[32, 2, A]`、`__metadata__` はちょうど `format_version` `1`、`latent_space` `minimax-h3-av-normalized`、`model_family` `minimax-h3`、`frames`（17k + 5、22〜362）、`fps` `24`、`width` と `height`（16·W と 16·H。W・Hは偶数、768×1344に収まること）で、すべて文字列。Tは (frames − 5) / 17 · 5 + 2、Aは frames · 5 / 3 を丸めたもの。値は有限で、DiTが出したまま（VAE自身の平均・標準偏差をかける前）の正規化された潜在です。ComfyUIのMiniMax H3の潜在からバッチの次元を除いたものにあたります。それ以外（ほかのキー、フレーム数や大きさに合わない形、テンソルの間のすき間や余分なバイト）は `400` `invalid_latents`。ヘッダは64 KiBまで、ファイルは `decode.parts.latent.max_bytes`（1344×768で362フレームなら約42 MB）までです。
- `POST /api/generate`（multipart）の `params` に `"output": "latent"`：ジョブ（`kind` は `latent`）はDiTが終わったところで止まります。動画は作らず保存もせず、プロジェクトには何も書きません。`completed` になるとジョブに `latents`（識別値・フレーム数・大きさ・形）が入り、`GET /api/jobs/{job_id}/result` がファイルを返します（`application/x-safetensors`、`X-H3cApp-SHA256` 付き）。H3cAppは新しい8件（合わせて192 MiBまで。いちばん新しいものは必ず残す）をメモリに置いて終了まで持ち、その後は `410` `result_gone`。`-x2` の大きさ（拡大は復号の後）と、画素ヘッドを持つpi-H3アダプタ（絵を潜在からではなく最後のステップから作る）は `400` `unsupported_param`。既定は `"output": "video"` です。
- `POST /api/decode` は `multipart/form-data` で、`latent` パート（`application/octet-stream` か `application/x-safetensors`）と任意の `params` パート（JSON。受けるのは `client_request_id` だけで、大きさ・長さ・モデル系統はファイルのメタデータから取ります）。`client_request_id` はファイルごとに新しくするか、付けないでください。同じIDで同じ潜在なら最初のジョブ（`200`、`"duplicate": true`）、違う潜在なら `409` `client_request_id_conflict` になります。受け取り方は文章条件と同じで、メモリ上に上限つきで、同時に2件まで、ディスクには書かず、ファイル名も読みません。通常のMiniMax-H3のみ（`409` `unsupported_model`）、その `FL2VA/video_vae` と `FL2VA/audio_vae` があること（`409` `no_vae`）、ほかに何も動いていないこと（`409` `busy`。復号中に送った生成も同じ）。
- 復号のジョブは、潜在そのものの大きさと長さでMP4（H.265、AACステレオ）に復号し、今開いているプロジェクトに `<日時>_decoded.mp4` として保存します。その記録は `decodedLatents`（識別値・フレーム数・大きさ）を持ち、シードを含め自分の設定はありません（`seed` は空。`GET /api/project` の `videos[]` には `seed` が付きません）（「設定を戻す」「続きを生成」はそう伝えます）。`GET /api/jobs/{job_id}` は実行中は `progress.fraction`（復号の区切りの進み）、`completed` になると `outputs[].path` を持ち、`GET /api/jobs/{job_id}/result` がMP4を返します。`POST /api/cancel {"job_id"}` で止まります（`cancelled`）。同じ潜在で同じ `client_request_id` なら同じジョブ（`"duplicate": true`）、違えば `409` です。
- 分けても一度でも同じ動画になります：`"output": "latent"` の潜在は、同じ生成を `"output": "video"` でしたときの潜在とバイト単位で同じで、復号すると同じフレームと音になります。ただしH.265のエンコードはバイト単位では繰り返せません（ハードウェアのエンコーダは、同じフレームでも毎回わずかに違うファイルを作ります）。比べるときはMP4のファイルではなく、復号したフレームを比べてください。

### 潜在から作り直す

外部の文章条件からの生成は、ノイズの代わりに潜在から始められます。ComfyUIのKSamplerの `denoise` と同じものです。`POST /api/generate` に `latent` パート（上のファイル）を足し、`params` に `"denoise"` を入れます。

```sh
printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -X POST http://127.0.0.1:8420/api/generate -H @- \
    -F 'params={"steps": 8, "seed": 7, "denoise": 0.6};type=application/json' \
    -F 'positive_conditioning=@rows.safetensors;type=application/octet-stream' \
    -F 'latent=@latents.safetensors;type=application/octet-stream'
# 202 {"job_id": "…", "kind": "video", "external_conditioning": {…, "initial_latents": {"sha256": "…"}, "denoise": 0.6}, …}
```

- `denoise` は0より大きく1以下の数（既定は1）。`steps` は実際に回すステップ数です。エンジンはモデルの通常のσの並びを floor(steps / denoise) ステップで作り、その最後の steps + 1 個を使います。たとえば `{"steps": 8, "denoise": 0.6}` なら、13ステップの最後の8ステップを回します（映像はσ 0.95から始まります）。映像の潜在は (1 − σ0) · 潜在 + σ0 · ノイズ から始まり、`denoise` 1（σ0が1）では映像はノイズから作ります。MiniMax H3のσの並びは始めが高く、8ステップなら `denoise` 0.2はσ 0.76、0.3は0.84、0.6は0.95、0.7は0.97から始まります。絵の中身を残すなら0.2〜0.3くらいです。0.6くらいからはほとんどノイズから描き直すので、絵の中身を書いていないプロンプトでは別の絵になります。
- 音は作り直しません。潜在の音声を、どのステップでもそのまま使います（`denoise` 1でも同じ）。ただし音声の潜在がすべて0のとき（ComfyUIのEmpty MiniMax H3 AV Latentが作るもの）は、そのままでは一定のうなりに復号されるので、無音の潜在（無音の波形を音声VAEでエンコードしたもの）に置き換え、音は無音になります（`external_conditioning.params.denoise.all_zero_audio` が `silence`）。
- 大きさと長さは潜在のものです。`seconds` と `size_profile` は `400` `unsupported_param`。`loras` のpi-H3アダプタ（独自のσの並びを持つ）も同じです。`latent` パートなしの `denoise` は `400` `invalid_params`。ステップの再利用はせず、どのステップも省かずに計算します。
- 出力は動画、`"output": "latent"` なら新しい潜在です。
- 潜在はエンジンが読む一時ファイルに書き、生成が終わったら消します。プロジェクトには何も入れません。ジョブと動画の記録には、潜在の識別値・フレーム数・大きさ（`initial_latents`）と `denoise` が残ります。重複判定は潜在の識別値と `denoise` を見ます（1と指定なしは同じ扱い）。
- `latent` パートは任意で、ほかのパートと同じく受け取ります（メモリ上、ディスクには書かない）。本文の上限は、文章条件と最大の潜在を合わせた大きさになりました（`external_conditioning.max_body_bytes`）。

### 映像・画像から潜在を作る

音つきの動画や画像を、H3cApp自身のVAEで上の潜在にエンコードできます。ComfyUIのVAE Encodeにあたるもので、その潜在から作り直したり、クライアント側のノードで使ったりするためです。ファイルをそのまま送る（`media`）か、潜在の大きさにそろえたフレームを送ります（`frames`）。

```sh
printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -X POST http://127.0.0.1:8420/api/encode/video -H @- \
    -F 'params={"seconds": 2, "start": 1.5};type=application/json' \
    -F 'media=@clip.mp4;type=video/mp4'
# 202 {"job_id": "…", "kind": "encode_video", "state": "running", "frames": 56, "width": 672, "height": 384, …}
# GET /api/jobs/$JOB_ID が completed になってから（JOB_ID は上の job_id）。
# -f：エラーの応答（それまでは 409）はファイルにしない
printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -f "http://127.0.0.1:8420/api/jobs/$JOB_ID/result" -H @- -o latents.safetensors
```

- `POST /api/encode/video` は `multipart/form-data` で、`media` と `frames` のどちらか一つ（どちらもないと `400` `missing_part`、両方あると `400` `invalid_params`）と、任意の `params` パート（JSON）を受けます。
- `media`：MP4かQuickTimeの動画、またはPNGかJPEGの画像で、512 MiBまで。先頭のバイトで見分けます（`application/octet-stream` か、合った種類。それ以外や、種類が中身と合わないもの、読めないものは `415` `unsupported_media`）。絵は大きさいっぱいに拡大縮小して中央に置き、はみ出した分を切り落とし、24 fpsで読みます。PNGの色の情報（`cICP`・`gAMA`・`cHRM`）は、macOSが読むときに使います。ffmpegで保存したフレーム（BT.709と記される）は、これを使わないツール（ComfyUIのLoad Imageなど）より暗く読まれるので、そうしたツールから同じ絵を `frames` で送ると潜在が違います。色の情報がなければ同じです。`params` は `size_profile`（`-x2` は不可。既定は絵の形に合う中サイズ）、`seconds`（1〜15。フレーム数は `POST /api/generate` と同じ作り方。既定は、動画なら `start` から使えるだけ（362フレームまで）、画像なら5）、`start`（動画の何秒目からか。既定は0）。求めたフレーム数に足りない動画は `400` `media_too_short`。画像は静止画になります（どのフレームも同じ絵で、音は無音）。動画は、そのフレームの下にある自身の音も一緒にエンコードします（ステレオ、32 kHz）。音のない動画は無音でエンコードします。
- `frames`：safetensorsで、`frames` U8 `[F, H, W, 3]`（RGB。Fは17k + 5で22〜362、H・Wは32の倍数で256〜1344、768×1344に収まること、24 fpsで撮ったもの）と、任意の `audio` F32 `[2, samples]`（ステレオ、チャンネルごとに並べる、有限、16秒まで）、`__metadata__` は `{"sample_rate": "32000"}`（`"fps": "24"` も書けます）。音が短ければ無音で埋め、長ければ切ります。それ以外は `400` `invalid_frames`。`size_profile`・`seconds`・`start` は `400` `unsupported_param`（大きさと長さはフレームのもの）。
- エンコードはComfyUIと同じです。17フレームずつの区切りを、それぞれ因果の履歴なしで始め、最後の区切りは最後のフレームの複製で埋めます。無音は無音としてエンコードし、全部0の潜在にはしません（全部0の潜在は復号するとうなりになります）。
- ファイルはAVFoundationが読む一時ファイルに書き、ジョブが終わったら消します。フレームは受け取ったまま読みます。プロジェクトには何も書きません。一度に1件、ほかに何も動いていないときだけ（`409` `busy`。その間に送った生成も同じ）。通常のMiniMax-H3のみで、`FL2VA/video_vae` と `FL2VA/audio_vae` があること。
- ジョブ（`kind` は `encode_video`）は `source`（送ったものの種類・識別値・大きさ、`start`、動画自身の大きさ）を持ち、`completed` になると `latents` が入ります。`GET /api/jobs/{job_id}/result` がファイルを返し、`"output": "latent"` の結果と同じく保持されます。`progress.fraction` はエンコーダの呼び出しを数え、`POST /api/cancel {"job_id"}` で呼び出しの間に止まります（`cancelled`）。同じファイル・同じ設定で同じ `client_request_id` なら同じジョブ（`"duplicate": true`）、違えば `409` です。
- 映像のエンコーダは、M5（24 GB）で672×384の17フレームごとに約15秒かかります。15秒の動画なら数分です。

### エンジンが生成の間に保持しているもの

`GET /api/cache` は、次の生成を早く始めるためにエンジンが保持しているものを返します。GPUの使用量ではありません。モデルの重みや生成中の作業メモリは含みません。

```json
{"taken_at": "2026-12-23T09:12:30.512Z", "fresh": true, "generating": false,
 "items": {"conditioning": {"entries": 1, "bytes": 3061760}, "refined_text": {"bytes": 734003},
           "adaln": {"bytes": 0}, "prepared_dit": {"kept": false, "bytes": null},
           "video_decoder": {"kept": false, "bytes": null}},
 "counted_bytes": 3795763, "kept_between_generations": ["conditioning", "refined_text", "adaln during a batch"],
 "keep_models_loaded": {"available": true, "enabled": false, "keeps": "nothing", "minimum_memory_gb": 64,
                        "set_in": "H3cApp settings (General > Generation)"},
 "note": "…"}
```

- 値はエンジンの直列キュー上で読み、生成中には読みません。生成中は前の生成が終わった時点の値を返します（`"fresh": false`、時点は `taken_at`）。
- `conditioning` は直前のプロンプト（または外部の行）のエンコード結果と参照です。`refined_text` はトークン精錬の出力、`adaln` はバッチ中に保持するAdaLNの予定表です。準備済みのDiTと動画デコーダは、保持しているかどうかだけを返し、大きさは数えません。
- `keep_models_loaded` は、アプリの「動画モデルを読み込んだままにする」の設定です（全体設定 > 生成 > モデルの保持。アプリでだけ変えられます。`GET /api/capabilities` の `cache` にも出ます）。オンのとき、生成のあと準備済みのDiTと動画デコーダ（とAdaLNの予定表）を次の1本まで残します（`"keeps": "prepared_dit and video_decoder"`、`kept_between_generations` にも出ます）。
  - 同じプロンプトの次の1本（バッチの2本目以降、シードだけを変えた作り直し）は、その準備を飛ばせます（数秒）。プロンプト・大きさ・長さ・ステップ数・計算方式・LoRA・int8キャッシュのファイルが変わると準備し直します。
  - 生成していないあいだもメモリを使います。128 GBのMacで12.6 GiB（SSDストリーミング）と46.6 GiB（常駐）、24 GBのM5で4.7 GiB（int8キャッシュ）でした。そのため、オンにできるのはメモリが64 GB以上のMacだけです（それより少ないと `"available": false`）。計算方式が「常駐」のときは、96 GBより少ないと動画デコーダだけを残します（`"keeps": "video_decoder"`）。
  - 画像の生成や拡大を始めると、先に解放します。`POST /api/cache/clear` でも解放します。

`POST /api/cache/clear` は、何も動いていないときにこれらをすべて解放し、解放前後の値を返します（`200`、`"cleared": true`、`freed_counted_bytes`）。

- 生成・バッチ・int8キャッシュの作成中は `409` `busy` を返します。
- キューが解放の順番に来る前に生成が依頼された場合も `409` で、何も解放しません。
- ほかの作業がキューを10秒より長く使っているときは `202` `"state": "queued"` を返します。解放が済んだかどうかは `GET /api/cache` で分かります。
- モデル・LoRA・アップロード・int8キャッシュのファイルには触れません。次の生成では文章をもう一度エンコードします。

## GPU の共有（H3cApp Prompt Helper のローカルの LLM）

H3cApp と H3cApp Prompt Helper のローカルの LLM（`h3_llm_worker`）は、`~/Library/Application Support/H3cApp/gpu.lock` を `flock(2)` で取り合って GPU を分ける。ワーカーは重みを読む前にこのファイルを排他で取り、終わるまで持つ。H3cApp は生成・クリップの結合・拡大・RefMod の作成のあいだ共有で持つ（ウィンドウどうしは止め合わない）。ワーカーが持っているあいだ、H3cApp は生成・拡大・RefMod を始めず、理由を返す（API では`409`、`POST /api/validate`では`problems`）。H3cApp が持っているあいだ、ワーカーは読み込まずに`gpu_busy`で終わる。どちらのプロセスが落ちても、ロックはカーネルが外す。ファイルの中身（ワーカーの`pid`など）は、だれが持っているかを示すためだけのもの。
