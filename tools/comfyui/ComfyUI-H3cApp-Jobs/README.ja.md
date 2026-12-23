# ComfyUI-H3cApp-Jobs

ComfyUIで作った文章条件から、同じMacの [H3cApp](https://github.com/JunzoKamahara/H3cApp) にMiniMax H3の動画を音声付きで生成させるノードです。H3cAppは自分のテキストエンコーダ（Qwen3-VL-32B）を使わないので、入っていなくても動きます。

**状況：** Issue #19 の Phase 1a。ComfyUIと同じ形で渡したH3cApp自身の条件では確認済みです。ComfyUIが実際に作った条件ではまだ確認していません。

## 必要なもの

- 外部条件に対応したH3cApp：`GET /api/capabilities` に `external_conditioning` があるもの。ローカルAPIをオンにしておく。
- H3cAppで有効な動画モデルが通常のMiniMax-H3であること。追加LoRAはなし。
- ComfyUI側：MiniMax H3のテキストエンコーダ（Qwen3-VL-32B）と、正条件を出す **CLIP Text Encode**。層は変えないこと（CLIP Set Last Layer を使わない）。H3cAppが前提にしているのは、50層目を通った後・最終正規化の前の隠れ状態です。ノードはテンソルからこれを確かめられません。

## インストール

`ComfyUI/custom_nodes/` に展開し（`ComfyUI/custom_nodes/ComfyUI-H3cApp-Jobs/` になる）、ComfyUIを再起動します。追加のパッケージは不要です。

`example_workflows/H3cApp_text_to_video.json`（ComfyUIにドラッグ）は **Load CLIP**（type `minimax`）→ **CLIP Text Encode** → このノード、の構成です。`H3cApp_text_to_video_api.json` は同じものをAPI形式にしたものです。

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

受けないもの：負条件・CFG（H3cAppのエンジンにない）、生成元にする画像・動画・音声、LoRA、他のモデル、速度の設定。これらはH3cAppのAPIの既定値になります。

確認用に、ComfyUIを起動する前に環境変数 `H3CAPP_SAVE_CONDITIONING` にフォルダを指定すると、送ったファイルを `<sha256>.safetensors` としてそこに残します（既定ではオフ）。

H3cAppが動画と一緒に記録するのは、行の識別値・行数・出力元だけで、行そのものは保存しません。H3cAppの画面とフォームは変わりません。

## ライセンス

MIT（`LICENSE` を参照）。
