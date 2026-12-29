# H3cApp

[English](README.md) | [日本語](README.ja.md)

**文章や写真から、音声付きのAI動画と静止画をMacだけで。**

H3cAppは、[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)とその画像モデルを、Apple SiliconのMac上でMetalとMPSGraphを使って動かすmacOSネイティブアプリです。モデルをダウンロードしたあとは、Mac上で生成します。

- **Macの中で生成** — クラウドの生成サービスは不要です。
- **メモリ24GBのMacで動作を確認しています。**
- **ターミナル操作・Python・PyTorch・ComfyUIは不要です。**
- **署名・公証済み** — ダウンロードして、アプリケーションフォルダに入れるだけです。

[macOS版をダウンロード](https://github.com/JunzoKamahara/H3cApp/releases/latest) | [はじめ方](https://junzokamahara.github.io/H3cApp/getting-started.html)

⭐ 使ってみて気に入ったら、このページ上部の「Star」を押していただけるとうれしいです。ほかの方に見つけてもらうきっかけになり、開発の励みにもなります。

**Powered by MiniMax H3** — H3cAppはMiniMaxの公式製品ではなく、独立したアプリです。

文章から静止画を描き、その画像や文章から動きと音のある動画を作れます（静止画はv0.10.0から）。

![H3cAppの画面](docs/assets/images/app-window.jpg)

## できること

- **文章から動画を生成**：場面を文章で説明するだけで、音声付き動画を作成できます。
- **写真から動画を生成**：最初の画像や最後の画像を指定できます。
- **静止画を描く・直す**：文章から静止画を作り、手元の画像や生成した画像を「カップを小鳥に替えて」のような指示で直せます。約8メガピクセルまでの大きさで描け、高解像度化もできます。気に入った1枚は、そのまま動画の最初の画像にできます。
- **参照画像・動画・音声を使って生成**：画像・動画・音声を参照にできます（追加のRef2VAモデルが必要）。一度符号化して小さなファイルに保存したRefMod（ComfyUI-MiniMaxH3Modと互換）も使えます。
- **声や歌に合わせる**：録音した声や音楽に合わせて動画を生成できます。
- **長い動画を作る**：動画の続きを生成し、複数の動画をつなげられます。
- **ComfyUIやスクリプトから使う**：ComfyUIのワークフローの生成エンジンとして使ったり、ローカルAPIでスクリプトから動かしたりできます。[ComfyUIから使う](https://junzokamahara.github.io/H3cApp/comfyui.html)・[APIの使い方](https://junzokamahara.github.io/H3cApp/api.html)を参照してください。
- **便利な機能**：生成途中のプレビュー、プロジェクト管理（新しいウィンドウは無題のプロジェクトで開き、あとから名前を付けて保存。動画を別のプロジェクトへ移動）、対応LoRAの利用など。

## 対応するMac

| 項目 | 動作要件 |
|---|---|
| Mac | **Apple Silicon搭載**のMacBook Air、MacBook Pro、Mac mini、iMac、Mac Studio、Mac Pro |
| チップ | Apple Mシリーズ（M1以降）。高速処理には**M5を推奨** |
| メモリ | **24GB以上を推奨** |
| macOS | macOS 15（Sequoia）以降 |
| 追加ソフト | 不要（配布アプリを利用する場合） |

**メモリについて：** M5・24GBのMacで動作確認済みです。**16GBは未テスト**のため動作を保証できません。**16GB未満のMacでの動作も確認できていません**。Intel Macにも対応していません。

M1〜M4のMacでも、常駐かSSDストリーミングの計算方式を利用できますが、生成速度は機種や設定によって異なります。

## モデルと必要なディスク容量

アプリ本体とは別に、動画生成に使うMiniMax H3のモデルをダウンロードします。迷ったら[モデルの選び方](https://junzokamahara.github.io/H3cApp/choose-model.html)をご覧ください。

| モデル構成 | 必要な保存容量（目安） | 特徴 |
|---|---:|---|
| **GGUF 標準（おすすめ）** | **約45GB** | 画質と容量のバランスがよい構成 |
| GGUF 軽量 | 約35GB | ディスク容量を抑えたい場合 |
| 公式モデル（BF16・FL2VA） | 約145GB | 量子化していない公式モデル |
| 公式モデル（BF16・FL2VA＋Ref2VA） | 約290GB | 参照画像・動画・音声も使える公式モデル |

表の数字は**モデルファイルの保存容量**であり、必要メモリではありません。GGUFの標準・軽量構成では、文章からの動画生成と最初・最後の画像を指定した生成が利用できます。参照画像・動画・音声を使うには、**追加のRef2VAモデル（約11〜21GB）**が必要です。

静止画を作るには、動画のモデルとは別に**画像モデル**を入れます。

| 画像モデル | 必要な保存容量（目安） | 特徴 |
|---|---:|---|
| MiniMax H3 Image | 約22GB | 動画モデルのテキストエンコーダを使うので、先に動画モデルが必要 |
| P-H3-Image（Pruna AI） | 約29GB | 動画モデルは不要。約8メガピクセルで最も良くなる |
| P-H3-Image（動画モデルを使う） | 約10GB | 入れてある動画モデルのDiTを使う。生成時間は約2倍 |

**軽量のテキストエンコーダ**（試験的、v0.13.0から）を、モデルに付属のQwen3-VL-32B（約18GB）の代わりに使えます。Qwen3-VL-4B・2Bと行列、またはQwen3.5-9Bと投影・LoRAで、ダウンロードは約4.6〜19.9GBです。詳細設定の「基本」で選んでダウンロードし、32Bを置かずにモデルを取り込むこともできます。文章からの動画、最初・最後の画像、参照画像、RefMod、MiniMax H3 Imageに使えます。参照の動画・音声、続きの生成、音声の指定には使えません。同じシードでも、標準とは別の動画になります。くわしくは[設定の解説](https://junzokamahara.github.io/H3cApp/settings.html#text-encoder)をご覧ください。

M5で高速化用のキャッシュを作る場合は、**モデルごとに約19GB**の追加容量が必要です。Ref2VAも使う場合は、Ref2VA用のキャッシュとしてさらに約19GBが必要です。v0.15.1から、M5でGGUF（Q4_K・Q8_0）やComfyUI形式のint8のモデルは、このキャッシュを作らずに生成する試験的な設定も選べます（既定はオフ。[説明](docs/GGUF.ja.md#キャッシュファイルなしでint8を使う試験的)）。ダウンロード中のファイルや生成動画の保存用にも余裕を確保してください。モデルは外付けSSDにも保存できます（画像モデルは、ダウンロードの画面の「保存する場所」で置く場所を選びます。v0.10.1から）。

詳しくは[GGUFモデルの説明](docs/GGUF.ja.md)を参照してください。4・6・8ステップで生成するMiniMax H3の派生モデル[HyperFlow H3 Flash](docs/GGUF.ja.md#hyperflow-h3-flash)も取り込めます（DiTはQ4_K_Mで約9GB）。ComfyUI用のint8量子化（ConvRotを含む）のDiTも[取り込めます](docs/GGUF.ja.md#comfyui-の-int8-形式convrotの-dit)。

## インストールと最初の動画

1. [リリースページ](https://github.com/JunzoKamahara/H3cApp/releases/latest)から最新版の**H3cApp .dmg**をダウンロードします。
2. .dmgを開き、**H3cApp**を**アプリケーション**フォルダにドラッグします。
3. H3cAppを開くと[制作設定ガイド](https://junzokamahara.github.io/H3cApp/creation-guide.html)が開き、お使いのMacに合ったモデルを用意します。最初は**まず試す**がおすすめです。次の版からは**H3cApp ＞ アップデートを確認…**で更新できます。
4. 「夕暮れの海辺。穏やかな波の音と暖かい光」のような文章を入力し、長さと大きさを選んで**生成**します。
5. 完成した動画を確認し、**「動画を書き出す…」**から保存します。

通常はMacの言語設定に従います。**H3cApp > 全体設定… > 言語**で英語・日本語・簡体字中国語（简体中文）を選ぶと、次にアプリを起動したときに切り替わります。

静止画を作るときは、ガイドで**静止画**を選ぶか、パネル左上の切り替えで**「画像」**を選び、モデルのメニューから画像モデルをダウンロードします。

生成には、Macの性能や設定によって数分以上かかる場合があります。配布版の利用にXcodeやコマンド操作は必要ありません。

画面付きの手順は[はじめての使い方](https://junzokamahara.github.io/H3cApp/getting-started.html)と[静止画をつくる・編集する](https://junzokamahara.github.io/H3cApp/image.html)をご覧ください。

## さらに詳しく

- [使い方ガイド（プロジェクト、静止画、動画の続きを作る・つなげて生成する）](docs/GUIDE.ja.md)
- [静止画をつくる・編集する](https://junzokamahara.github.io/H3cApp/image.html) · [静止画を見比べる（モデルと高解像度化の比較）](https://junzokamahara.github.io/H3cApp/image-compare.html)
- [GGUFモデルのダウンロードと取り込み](docs/GGUF.ja.md)
- [RefMod（保存した参照）の作り方と使い方](docs/REFMOD.ja.md)
- [操作ガイドと詳細設定](https://junzokamahara.github.io/H3cApp/guide.html)
- [ComfyUIから使う（ノードとサンプルのワークフロー）](https://junzokamahara.github.io/H3cApp/comfyui.html) · [APIの使い方（トークン、ほかの機械から使う）](https://junzokamahara.github.io/H3cApp/api.html)
- [技術資料](docs/TECHNICAL.ja.md) · [ローカルAPIの仕様](docs/API.ja.md) · [ソースからのビルド](docs/BUILD.ja.md)
- [よくある質問](https://junzokamahara.github.io/H3cApp/faq.html) · [不具合の報告](https://github.com/JunzoKamahara/H3cApp/issues)

## 動画・画像の公開とライセンス

生成した動画や画像を公開するときは、MiniMax H3の利用条件に従い、**AIで生成したことを明示してください**。「動画を書き出す…」では、映像に「AI-generated with MiniMax H3」の表示を入れられます（初期設定でオン）。投稿先のAI生成ラベルや説明欄で示す方法もあります。動画ファイルと画像（PNG）のメタデータにもAI生成情報が記録されます。

H3cApp本体は[MITライセンス](LICENSE)で公開され、[antirez/h3.c](https://github.com/antirez/h3.c)を基にしています。**モデルには別のライセンス**が適用されます。利用前に[MiniMax H3のライセンス](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)などを確認してください。静止画のモデルのうちMiniMax H3 Imageには、動画モデルとは別の[MiniMax-H3-Image Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/5f90473023975e6271b0ed1dd84c4e88e4bbc6d3/LICENSE)が適用されます（EU・英国・韓国・米国では、モデルも作った画像も使えません）。P-H3-Imageには、動画モデルと同じライセンスが適用されます。[第三者ライセンス表記](THIRD_PARTY_NOTICES.md)と[動画メタデータの技術説明](docs/TECHNICAL.ja.md#ライセンス)も参照できます。
