# ComfyUI-H3cApp-Jobs

ComfyUIで作った文章条件から、同じMacの [H3cApp](https://github.com/JunzoKamahara/H3cApp) にMiniMax H3の動画を音声付きで生成させるノードです。H3cAppは自分のテキストエンコーダ（Qwen3-VL-32B）を使わないので、入っていなくても動きます。

もう1つのノード **H3cApp Text Encode** は、H3cApp自身のテキストエンコーダでプロンプトからその条件を作ります（Phase 1b）。さらに2つのノードが、生成を潜在のところで、ComfyUIのMiniMax H3の音声付き動画の `LATENT` として分けます（Phase 2）：**H3cApp Latent from Conditioning** はH3cAppのDiTだけを、**H3cApp Decode Latent** はH3cAppのVAEだけを動かします。**H3cApp Encode Video** は、絵とその音をH3cAppのVAEでその潜在にエンコードします。

**状況：** Issue #19 の Phase 1a・1b・2。動画・文章エンコード・pi-H3 はMac StudioのComfyUI 0.49.0で確認済みです。潜在の2つのノードも同じ画面で確認し、ComfyUIの空の潜在（`EmptyMiniMaxH3LatentAV`）の復号と、ComfyUIの映像VAE（`VAEDecode`・`VAEEncode`）との行き来も動きました。H3cApp Encode Videoも、絵・拡大縮小した絵・音つきの動画で確認しました（32 kHz以外の音をtorchaudioでそろえるところはまだ確かめていません）。ComfyUIの音声VAEでの復号と、ComfyUI自身のMiniMax H3のサンプラーとの組み合わせはまだ確かめていません。

## 必要なもの

- 外部条件に対応したH3cApp：`GET /api/capabilities` に `external_conditioning` があるもの。ローカルAPIをオンにしておく。
- H3cAppで有効な動画モデルが通常のMiniMax-H3であること。LoRAはなしか、H3cAppに登録したpi-H3のアダプタ1つ（`pi_h3_adapter`）。
- ComfyUI側：MiniMax H3のテキストエンコーダ（Qwen3-VL-32B）と、正条件を出す **CLIP Text Encode**。層は変えないこと（CLIP Set Last Layer を使わない）。H3cAppが前提にしているのは、50層目を通った後・最終正規化の前の隠れ状態です。ノードはテンソルからこれを確かめられません。

## インストール

`ComfyUI/custom_nodes/` に展開し（`ComfyUI/custom_nodes/ComfyUI-H3cApp-Jobs/` になる）、ComfyUIを再起動します。追加のパッケージは不要です。

`example_workflows/H3cApp_text_to_video.json`（ComfyUIにドラッグ）は **Load CLIP**（type `minimax`）→ **CLIP Text Encode** → このノード、の構成です。`H3cApp_text_to_video_api.json` は同じものをAPI形式にしたものです。`H3cApp_text_encode_to_video.json`（と `_api.json`）は代わりにH3cApp自身のテキストエンコーダを使います：**H3cApp Text Encode** → このノードで、ComfyUIにテキストエンコーダを読み込みません。

## ノード：H3cApp Video from Conditioning (MiniMax H3)

| 入力 | 意味 |
|---|---|
| `conditioning` | 正条件1件、文章のみ。 |
| `seconds` | 1〜15秒。 |
| `size_profile` | `square-medium`（512×512）など。`-x2` は拡大版。このMacで扱えない大きさはH3cAppが断ります。 |
| `steps` | 2〜40。 |
| `seed` | 同じseedと条件なら同じ動画になります。 |
| `server_url` | 既定は `http://127.0.0.1:8420`。 |
| `api_token` | 空のままでよい（このMacのH3cAppのトークンを読みます）。 |
| `timeout_seconds` | これを過ぎるとジョブを中止します。 |
| `copy_video` | `auto`：H3cAppがほかの機械で動いているときに、MP4をComfyUIの `output/H3cApp` にダウンロードします（下記）。 |
| `pi_h3_adapter` | 空なら通常のMiniMax H3。H3cAppに登録したpi-H3のアダプタの名前を入れると、その強さで使います。`steps` はアダプタのステップ数（2か4）にします。 |
| `gguf_int8_stream` | 試験的（H3cApp v0.15.1以降）。`app setting`（既定）：H3cAppの詳細設定に従います。`on`：int8キャッシュのファイルを読む代わりに、モデルのファイルからint8をとります。キャッシュファイルは要りません。GGUF（Q4_K・Q8_0）からは、ブロックを読むたびにint8を作ります（動画は同じで、1〜2%ほど遅くなります）。ComfyUI形式のint8（ConvRot）のsafetensorsは、int8の値をそのまま使います（同じシードでも細部が変わります。速さはキャッシュとほぼ同じです。pi-H3とは併用できません）。計算方式がint8キャッシュでないMacや、どちらの形式でもないモデルでは断られます。`off`：キャッシュファイルを読みます。 |

出力は `video_path`（H3cAppで開いているプロジェクトに保存されたMP4）と `job_id` です。
ComfyUIはこれをノードの上に表示しないので、例のワークフローのように `video_path` をComfyUIの「Preview as Text」（`PreviewAny`）につないでください。

進捗バーはH3cAppの画面の進捗に合わせて進みます。「生成後の制御」を使うと、ComfyUIは実行を送った直後に画面のseedを次の値に変えます。その実行で使ったseedは1つ前の値で、H3cAppのジョブと動画の名前に出ます。

ノードがすること：

1. 条件を検査します。受けるのは1件・バッチ1・`[1, 行数, 5120]`、1〜2,048行です。`minimax_token_tags` はすべて1（文章のみ）でなければなりません。行を隠すattention mask、範囲・時間区間・強さの指定、フック、参照は受けません。それ以外は理由付きで断り、合わせるために削ることはしません。
2. 値をBF16に丸め、H3cAppが受け付けるsafetensorsにします。
3. `GET /api/capabilities` を読み、H3cAppが断るものは送る前に断ります。
4. `POST /api/generate`（multipart/form-data）を1回だけ送り、H3cAppが返す行の識別値が送ったものと同じか確かめます。
5. 動画が保存されるまで `GET /api/jobs/{id}` を追います。ComfyUIで中止するとH3cAppのジョブも中止します。

エラーは原因を示します：H3cAppが起動していない・ローカルAPIがオフ（`unreachable`）、トークンが受け付けられない（401。同じMacなら `api_token` は空にする）、H3cAppが断った内容と理由、H3cApp側でジョブが失敗・中止された。

受けないもの：負条件・CFG（H3cAppのエンジンにない）、生成元にする画像・動画・音声、pi-H3のアダプタ1つ以外のLoRA、他のモデル、速度の設定。これらはH3cAppのAPIの既定値になります。

確認用に、ComfyUIを起動する前に環境変数 `H3CAPP_SAVE_CONDITIONING` にフォルダを指定すると、送ったファイルを `<sha256>.safetensors` としてそこに残します（既定ではオフ）。

H3cAppが動画と一緒に記録するのは、行の識別値・行数・出力元だけで、行そのものは保存しません。H3cAppの画面とフォームは変わりません。

## ノード：H3cApp Text Encode (MiniMax H3)

H3cApp自身のテキストエンコーダ（H3cAppを動かしているMacのQwen3-VL-32B）でプロンプトをエンコードし、ComfyUIの `CONDITIONING` を返します。ComfyUIにテキストエンコーダを読み込む必要はありません。行はそのプロンプトで生成するときに読むものと同じなので、このノードを **H3cApp Video from Conditioning** につなぎ、同じ設定・同じseedにすれば、H3cAppにプロンプトを入れたときと同じ動画になります。MiniMax H3の文章条件を受けるほかのノードにもつなげます。

| 入力 | 意味 |
|---|---|
| `text` | プロンプト。2,048トークンまで。前後の空白はH3cAppと同じく除きます。 |
| `server_url`、`api_token` | 上と同じ。 |
| `timeout_seconds` | これを過ぎるとジョブを中止します。 |

出力：`conditioning`。float32 `[1, 行数, 5120]` と `{"pooled_output": None, "minimax_token_tags": 全1}` で、ComfyUIのMiniMax H3テキストエンコーダと同じ形です。torchを使います（ComfyUIにあります）。

`GET /api/capabilities` に `text_encode` があるH3cAppと、テキストエンコーダが入った通常のMiniMax-H3モデルが必要です。`POST /api/encode/text` を送ってジョブを追い、`GET /api/jobs/{id}/result` からファイルを受け取り、H3cAppが返す識別値と行が合うか確かめます。軽量テキストエンコーダは選べません（その行はMiniMax H3自身のものではないため）。

## ノード：H3cApp Latent from Conditioning と H3cApp Decode Latent (MiniMax H3)

動画のノードがすることを潜在のところで2つに分け、H3cAppのDiTとVAEの間にComfyUIのノードを挟んだり、どちらかをComfyUIのものに置き換えたりできるようにします。

**H3cApp Latent from Conditioning** の入力は動画のノードと同じで、`copy_video` と `-x2` の大きさ（復号の後で拡大するため）がありません。H3cAppはDiTの後で止まり（`"output": "latent"`）、プロジェクトには何も保存しません。出力の `latent` はComfyUIのMiniMax H3の音声付き動画の潜在、`{"samples": NestedTensor((video [1, 24, T, H/16, W/16], audio [1, 32, 2, A]))}` で、float32・正規化済みです。**Empty MiniMax H3 AV Latent** やMiniMax H3を使うComfyUIのサンプラーと同じ形です。自前の画素ヘッドを持つpi-H3アダプタは断ります（その絵はこの潜在から作られないため）。

**H3cApp Decode Latent** はその潜在を受け取り、H3cAppの映像と音声のVAEで音声付きのMP4に復号させ、H3cAppで開いているプロジェクトに保存します（`POST /api/decode`）。出力は `video_path` と `job_id` で、`copy_video` は動画のノードと同じです。H3cAppに残る動画の記録は、潜在の識別値・長さ・大きさだけで、プロンプトや設定はありません。受け付けるのは、バッチ1、ノイズマスクなし、22〜362フレーム（17k+5）、768×1344以内で偶数の潜在の大きさです。それ以外は、送る前に理由を付けて断ります。

潜在はsafetensorsのファイル（`video_latent` F32 `[24, T, H, W]`、`audio_latent` F32 `[32, 2, A]`、メタデータ `format_version`・`latent_space`・`model_family`・`frames`・`fps`・`width`・`height`）で受け渡し、行きも帰りもH3cAppが示すSHA-256と照らし合わせます。同じMacでは、H3cApp Latent from Conditioning → H3cApp Decode Latent で、同じ設定とシードの動画のノードと同じフレームと音になります。MP4のファイル自体はバイト単位では一致しません。H.265のハードウェアエンコーダは、同じフレームでも毎回同じバイト列を作らないためです。

`example_workflows/H3cApp_latent_split.json`（と `_api.json`）は **H3cApp Text Encode** → **H3cApp Latent from Conditioning** → **H3cApp Decode Latent** の構成です。

## 潜在から作り直す（MiniMax H3）

**H3cApp Video from Conditioning** と **H3cApp Latent from Conditioning** には、任意の `latent` 入力と `denoise`（0.01〜1、既定は1）があります。潜在をつなぐと、H3cAppはノイズの代わりにその潜在から始めます。ComfyUIのKSamplerの `denoise` と同じです。`steps` は実際に回すステップ数で、steps / denoise ステップの並びの最後の部分を回します（8ステップ・0.6なら、13ステップの最後の8ステップ）。大きさと長さは潜在のものを使うので、`seconds` と `size_profile` は送りません。潜在の音はそのまま使い、作り直すのは映像だけです。denoise が1なら、映像はノイズから作ります。音がすべて0の潜在（**Empty MiniMax H3 AV Latent** が作るもの）からは、音が無音の動画を作ります。0のままでは一定のうなりに復号されるので、H3cAppが無音の潜在に置き換えます（この置き換えをしない古いH3cAppには、送る前に断ります）。映像も音もノイズから作るときは、`latent` をつながないでください。pi-H3アダプタは断り（独自のσの並びを持つため）、どのステップも省かずに計算します。潜在は、H3cAppが受け取ったものとして示すSHA-256と照らし合わせます。H3cAppに残るのはその識別値と denoise だけで、潜在そのものは残りません。

`example_workflows/H3cApp_regenerate_from_latent.json`（と `_api.json`）は、**H3cApp Latent from Conditioning** で最初の1本（シード1919）を作って復号し、その映像を **H3cApp Video from Conditioning** の denoise 0.6（シード7）で作り直す構成です。

## ノード：H3cApp Encode Video (MiniMax H3)

絵と、その音を、H3cApp自身の映像・音声VAEでComfyUIのMiniMax H3の音声付き動画の `LATENT` にエンコードします。ComfyUIのVAE EncodeがMiniMax H3のVAEでするのと同じことで、その潜在から作り直したり（上）、ComfyUI自身のノードで使ったりするためです。H3cAppのプロジェクトには何も保存しません。

- `images`（ComfyUIの `IMAGE`）：24 fpsで撮ったフレーム、または `still_seconds`（1〜15、既定は5）の静止画にする1枚の絵。長いフレームの並びは、最初の17k + 5フレーム（22〜362）を使います。22フレームに満たないものは断ります。ほかのフレームレートの動画は、24 fpsで読み込んでください（フレームの時間は変えません）。
- `size_profile`：潜在の大きさで、`-x2` はありません。`auto`（既定）は絵の形に合う中サイズです。絵は大きさいっぱいに拡大縮小して中央に置き、はみ出した分を切り落とします（H3cAppがファイルを読むときと同じ）。ComfyUIのLoad ImageはPNGの色の情報（`cICP`・`gAMA`・`cHRM`）を使いませんが、H3cAppはファイルを読むときに使います。そのため、これを持つPNG（ffmpegで保存したフレームはBT.709と記されます）は、このノードを通したときと、ファイルのままH3cAppのAPIに送ったときとで、エンコードの結果が違います。色の情報のないPNGなら、潜在はバイト単位で同じです。
- `audio`（任意、ComfyUIの `AUDIO`）：フレームの下にある音。32 kHzのステレオにそろえ（32 kHz以外はtorchaudioが要ります）、フレームの長さで切ります。短い音は無音で埋めます。つながないと無音をエンコードします（全部0の潜在にはしません。全部0は復号するとうなりになります）。
- フレームと音は、1つのsafetensorsのパートとしてH3cAppに送ります（`POST /api/encode/video`）。H3cAppが受け取ったもののSHA-256と、返した潜在のSHA-256の両方を照らし合わせます。
- 映像のエンコーダは、M5（24 GB）で672×384の17フレームごとに約15秒かかります。

`example_workflows/H3cApp_encode_picture_and_regenerate.json`（と `_api.json`）は、ComfyUIの `example.png` を2秒の静止画としてエンコードして復号し、プロンプトから **H3cApp Video from Conditioning** の denoise 0.3（シード7）で作り直す構成です。MiniMax H3のσの並びは始めが高く、8ステップなら denoise 0.3 で映像はσ 0.84から、0.7ではσ 0.97から始まり、ほとんどノイズから描き直します（絵の中身を書いていないプロンプトでは別の絵になります）。絵を残すなら0.2〜0.3くらいで、上げるほど動きも変化も大きくなります。

## ほかの機械のH3cApp（LinuxのComfyUIなど）

ノードはmacOSのものを使わないので、Linux上のComfyUI（32BのテキストエンコーダをNVIDIAのGPUで動かせます）から、MacのH3cAppに送れます。

- SSHのトンネルでMacにつなぐ方法（Macで「リモートログイン」をオン）：通信が暗号化され、`server_url` はそのままで使えます。`ssh -L 8420:127.0.0.1:8420 <ユーザー名>@<Mac名>.local`。手元のポートも 8420 のままにしてください（H3cAppはアドレスのポートが自分のものと同じときだけ生成を受け付け、違うと `403 host_not_allowed` になります。この機械でH3cAppを動かしているとポートが使えません）。トンネルでは `server_url` がこの機械を指すので、`copy_video` は `yes` にします。
- H3cAppの全体設定で「同じネットワークのほかの機器からAPIを使えるようにする」をオンにし、`server_url` を `http://<Mac名>.local:8420` かMacのアドレスにする方法：通信は暗号化されないHTTPなので、信頼できるネットワークだけで使ってください。
- トークンは `api_token` か、ComfyUIの環境変数 `H3CAPP_TOKEN` で渡します（H3cAppの全体設定 > API にあり、ほかの機器からの接続をオンにしている間は変わりません）。ComfyUIの機械で動いているH3cAppのトークンファイルは、`server_url` がその機械（`127.0.0.1`・`localhost`・`::1`）のときだけ読むので、ほかのアドレスを指すワークフローにそのトークンが送られることはありません。
- `copy_video`（既定は `auto`）：`server_url` がこの機械でなければ、MP4をComfyUIの `output/H3cApp` にダウンロードし（同名のファイルは置き換えない）、そのパスを返して動画を表示します。`yes` は常にダウンロード、`no` はMac上のパスを返します。動画を返さない実行では、前の実行の動画をノードの下から消し、ノードの高さを元に戻します（`js/` のスクリプト。ComfyUIが読み込みます）。

## ライセンス

MIT（`LICENSE` を参照）。
