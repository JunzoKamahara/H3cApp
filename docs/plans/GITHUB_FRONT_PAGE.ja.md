# GitHubの入口（About・Topics・README冒頭・サイト）の変更案

2026年12月12日 ｜ README とサイトはブランチ `readme-front-page` にコミット（未push）。About と Topics は未適用で、リポジトリ右上の歯車（Edit repository details）から反映する。

## 1　About（Description）

今の説明（146文字）：

> Native macOS app for MiniMax-H3 (text/image/video-to-video-with-audio diffusion) on Apple Silicon — Metal/MPSGraph only, no Python or cloud calls.

差し替え案（200文字、Pythonの `len()` で検算済み）：

```text
Native macOS app for MiniMax H3. Generate AI videos with sound & images locally on Apple Silicon via Metal/MPSGraph. Tested on a 24GB Mac. Signed & notarized. No Terminal, Python, PyTorch, or ComfyUI.
```

Website欄は今のまま（https://junzokamahara.github.io/H3cApp/）。

## 2　Topics

今は19個。20個目に `image-generation` を足す（Topicsは20個まで）。静止画の比重が増えたら、`generative-video` を `text-to-image` に替えることを検討する。

今の19個：ai-video, apple-silicon, diffusion-models, generative-video, gguf, image-to-video, lip-sync, local-ai, lora, mac-app, mac-native, macos, metal, minimax, minimax-h3, swiftui, text-to-video, video-generation, video-to-video

## 3　README冒頭（英日）

今のREADME冒頭に出ていない強み：PyTorch不要、ComfyUI不要、ターミナル操作不要、署名・公証済み（README全体にも書かれていない）、24GBで確認済み（動作条件の表にだけある）、ダウンロードへの直接リンク。

スクリーンショットより上を、次のように差し替える。今の冒頭の段落は消さずに、この下の「What you can do」の前に回してもよい。

ダウンロードリンクは、版ごとに書き換えなくて済むように `releases/latest` を使う（サイトのボタンは版番号付きのDMGに直接つながっており、リリースのたびに更新している。READMEはその対象にしない）。

### README.md

```markdown
# H3cApp

[English](README.md) | [日本語](README.ja.md)

**Create AI videos with sound and still images directly on your Mac.**

H3cApp is a native macOS app that runs [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) and its image models on Apple Silicon using Metal and MPSGraph. After you download a model, generation runs on your Mac.

- **Local generation** — no cloud generation service.
- **Tested on a Mac with 24 GB of unified memory.**
- **No Terminal, Python, PyTorch, or ComfyUI required.**
- **Signed and notarized** — download, drag to Applications, and launch.

[Download for macOS](https://github.com/JunzoKamahara/H3cApp/releases/latest) | [Getting Started](https://junzokamahara.github.io/H3cApp/en/getting-started.html)

⭐ If you enjoy H3cApp, a star on GitHub helps others find it and encourages further development.

**Powered by MiniMax H3** — an independent app, not an official MiniMax product.
```

### README.ja.md

```markdown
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
```

確かめたこと：

- 「24GBで確認」：動作条件の表は「24GB以上を推奨」、実測はM5・24GB。M1〜M4の24GBは実機で確かめていないので、「24GBのMacで確認」より強い言い方（「24GBのMacなら動く」など）はしない。
- 「Local generation」：モデルの取得（推奨のGGUFで約45GB）はネットワークを使う。今のREADMEと同じく「モデルをダウンロードしたあとは」と添える。
- 「署名・公証済み」：配布DMGは Developer ID で署名・公証している（リリース手順どおり）。READMEとサイトにはまだ書いていない。

## 4　サイトのダウンロード欄（日英）

`docs/index.html` と `docs/en/index.html` の `#download` で、`cta-row` の直後、`.note` の前に1行足す。冒頭（ヒーロー）のボタンの下には入れない（控えめにするため）。

```html
<p class="small">気に入ったら、<a href="https://github.com/JunzoKamahara/H3cApp">GitHubのリポジトリ</a>で「Star」を押していただけるとうれしいです。ほかの方に見つけてもらうきっかけになり、開発の励みにもなります。</p>
```

```html
<p class="small">If you enjoy H3cApp, a star on <a href="https://github.com/JunzoKamahara/H3cApp">its GitHub repository</a> helps others find it and encourages further development.</p>
```

## releases/latest の向き先

README のダウンロードリンクは `releases/latest` なので、Latest が H3cApp 本体を指していることが前提。2026年12月12日時点では v0.13.4 を指す（302 で `releases/tag/v0.13.4` へ）。Prompt Helper 0.1.0 は `--latest=false` で公開済みで、Latest ではない。Prompt Helper を出すときは今後も `gh release create … --latest=false` にする（リリース手順の記録どおり）。

## 反映の順

1. About と Topics（GitHubの画面で。コミット不要）。
2. README.md と README.ja.md の冒頭（同じコミットで）。
3. サイトの2ページ（README と同じコミットでよい）。
