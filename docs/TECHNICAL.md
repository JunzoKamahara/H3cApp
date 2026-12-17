# H3cApp technical reference

[English](TECHNICAL.md) | [日本語](TECHNICAL.ja.md)

Technical details and measurements moved from the v0.6.4 README. Times are examples, not performance guarantees. First-time users should start with the [README](../README.md).

Related documentation: [Local API](API.md) · [Building and testing](BUILD.md) · [GGUF models](GGUF.md)

## Features

- **GGUF (quantized) models** (v0.6.0): download a quantized DiT and text
  encoder from Hugging Face (unsloth, Qwen and other publishers, or any
  repository or URL) or import GGUF files you have, and use them like the
  official model — see [GGUF.md](GGUF.md).
- **ComfyUI int8 (ConvRot) DiTs**: an int8-quantized DiT made for ComfyUI
  (one safetensors file: int8 weights, a scale per row and a `comfy_quant`
  JSON, including ConvRot, where columns are rotated 256 at a time by a
  Hadamard matrix) is read. The plain weights are restored on the CPU as the
  file loads (`load_comfy_int8` in `h3_weights.c`, arithmetic in
  `h3_quant.c`); SSD streaming reads the int8 values as they are and
  restores them on the GPU (`h3_gpu_comfy_int8_expand`, bit-identical to the
  CPU) — see [GGUF.md](GGUF.md#comfyui-int8-convrot-dits).
- **Text-to-video+audio** (T2VA): a prompt alone produces a synchronized
  HEVC (or H.264) + AAC clip.
- **First/last-frame conditioning** (FL2VA): anchor a generation's opening
  and/or closing frame (the app's first/last-image mode, or the API's
  `first_frame_path`/`last_frame_path`).
- **Reference conditioning** (Ref2VA), ordered and mixable: images, videos
  (with or without embedded audio), and standalone audio files as
  style/content references (the app's reference-image/video/audio mode, or
  the API's `reference_paths`). An audio file can't be the only reference —
  it needs at least one image or video reference alongside it. References
  appear to the model in order as `<Picture N>`/`<Video N>`. All reference
  reads and generated-video writes go through native AVFoundation/ImageIO.
- **RefMods**: references saved as `.safetensors` files of already encoded
  latents, in the format of the ComfyUI node pack ComfyUI-MiniMaxH3Mod
  (image, video or audio; single files and bundles). They join the DiT's
  references like the others but are not shown to Qwen, so the prompt
  carries no `<Picture N>` for them. The app makes them from a reference
  (Full, one image or several stacked) and keeps them in a RefMods folder;
  see "RefMods: saved reference latents" below, and [REFMOD.md](REFMOD.md)
  for how to use them.
- **Lip sync** (forced audio): choose a voice or song in the panel (Match
  a Voice or Song, with a start offset) and the picture is generated to
  match it - the audio is given to the model clean at every step and the
  video carries the file's own sound (API: `forced_audio_path`). Best at
  medium size or larger: at the small 448x256 size it makes colored light
  blobs more likely.
- **Continuing a video**: Continue This Video (in Project Videos, or for
  the video in the preview) makes a new clip that carries on from a
  project video - its last 22 frames (about 0.9 s) and their sound are
  held at the start of the new clip, the way ComfyUI's H3 Motion Context
  node does it (see [How joined generation works](#how-joined-generation-works)) - and Join Up to Here and Export cross-fades a chain of
  them into one video in the project, listed with its clips folded under
  it. With lip sync, each
  continuation takes the audio on from where the last one ended, for long
  lip-synced videos. Every generated video keeps its latents next to it
  (`.h3lt`, about 3.6 MB for 5 s at medium size) for this. A continuation
  takes about 20% longer than a new clip (446 s vs 364 s for 5 s at medium
  size on a 24 GB M5); lip sync adds almost nothing, and joining three
  clips takes under a second. The panel offers Continue once a video is
  in the preview (a video outside any project is saved as one first), and
  Join and Export when that video continues another.
- **Joined generation**: the length menu has 1-15 s in one generation, then
  15 s Joined and Custom Clips…. 15 s Joined is made of clips of about 7 s
  (or 5 s, in Advanced Settings), Custom Clips of clips whose length,
  directions, images and lip-sync audio are set one by one; each clip
  continues the one before, and they are joined automatically over their
  overlaps; the joined video is the one in the project's list, with
  its clips folded under it (kept in `chains/<name>/`), and it can be
  continued like any other. With lip sync the audio moves on clip by clip;
  clips that start past its end make their own sound. 15 s this way took
  about 23-25% less time than one 362-frame generation (the longest one
  generation can make) at medium size; a joined length costs about 105 s
  per second of video at medium size on a 24 GB M5. See
  [Joined generation: how to use it](GUIDE.md#joined-generation-how-to-use-it).
- **Memory-aware reference-video sizing**: a large reference video is
  automatically downscaled based on the machine's physical RAM
  (`h3_reference_max_pixels()` in [h3_host.c](../src/core/h3_host.c)) before it reaches
  the model, rather than always targeting the same fixed cap regardless of
  what the machine can hold. See [Reference-conditioning cost](#reference-conditioning-cost-why-a-bigger-reference-is-not-free) below for why this matters.
- **Stackable LoRAs**: the model manager keeps a library of LoRA files;
  any of them (up to 8) can be switched on at once, each with its own
  strength, and they add up. Every published H3 layout loads as-is —
  diffusers/PEFT (`to_q`/`to_k`/`to_v`), ComfyUI
  (`diffusion_model.blocks.N...`), kohya (`lora_unet_...`) and plain native
  names, BF16/F16/F32, any rank, full or partial coverage — and the manager
  shows what each file touches (format, blocks, rank). Adapters work in all
  three compute modes with no fused cache files: the engine adds the
  stacked delta to each weight on the GPU as it is loaded or streamed in
  (see [LoRA](#lora)). A 4-step Turbo distillation LoRA (from
  [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo))
  works end to end; each LoRA can carry a recommended step count
  (auto-detected from names like `..._4step_...`), and switching such a
  Turbo LoRA on moves the generation to that many steps. Each LoRA also has
  a **step rule** (auto / Euler / re-noise) and an **audio shift**, for
  few-step adapters trained with another sampler, such as
  [DMAD](https://github.com/Yzmblog/DMAD) (see
  [Step rule and audio shift](#step-rule-and-audio-shift)).
- **Progress previews** (v0.6.2): with "Show progress previews while
  generating" on in General Settings > Generation, a frame of the finished video the model
  currently predicts is shown about five times per video while noise is
  removed. The heavy video VAE doesn't run: a small decoder (taeh3 from
  madebyollin/taehv, MIT, 22.7 MB, downloaded the first time) runs with
  MPSGraph, so generation time barely changes. API: `GET /api/preview` (PNG),
  `POST /api/preview/settings` (`{"enabled": true}`), and `denoise_preview` in
  `/api/status`.
- **Three compute modes**, see [Compute modes](#compute-modes): a fast int8
  attention cache, a resident mode for a Mac with memory to spare that
  needs no cache file, and a slow-but-low-memory SSD-streaming mode.
- **Speed modes**: standard / fast / fastest, bundling the engine's own
  approximations - transformer-core reuse across steps (`core_reuse`,
  scaled to the step count) and token reduction - about 2.7x / 2.9x faster
  in the DiT phase at 20 steps; see [Speed modes](#speed-modes).
- **Fast mode (experimental, M5)**: runs the DiT's attention on ccv's int8
  attention kernel - about 1.44x faster for a 15 s clip at 20 steps, little
  or no gain for short clips; off by default. See
  [Fast mode](#fast-mode-experimental).
- **Projects**: a project is a folder (by default `~/Movies/H3cApp/<name>`)
  holding `project.json` (the prompt and every setting), `references/`
  (copies of the images, videos and audio used) and each generated video,
  named `<date>-<time>_seed<seed>.mp4` with a `.json` record of its exact
  request. Videos stay until you delete them (to the Trash). Opening a
  project restores its form; Restore Settings on a video pins its seed to
  make it again. Generated videos can be used as references, and the
  composer's count makes several videos in a row with different seeds (with
  a fixed seed, only the first uses it; the rest are random) into the project - with none open, generating first
  asks for a new or existing project, and asks before replacing an existing
  project's different prompt and settings; after the first, each one
  reuses the encoded prompt and references (about 8 s saved for text,
  ~14 s with a reference image). Without a project the result
  is a temp file, as before; Save as Project names a project from the
  current form and moves that video into it with its record (its input
  files are copied in too). The same request and seed give the same
  frames, bit for bit; the MP4 file itself can still differ invisibly
  (around 57-60 dB PSNR) because the hardware encoder isn't bit-exact.
- **Sizes**: the composer picks a shape (landscape / square / portrait)
  and a size 小/中/大 (small / medium / large), each optionally upscaled 2x
  after generation (Accelerate's high-quality resampling; it adds seconds,
  not minutes). Generated canvases: square 256 / 512 / 768, landscape
  448x256 / 672x384 / 960x544, portrait the same turned upright - so the
  largest upscaled outputs are 1536x1536 and 1920x1088 / 1088x1920. The
  advanced settings take a custom finished size instead (multiples of 32;
  with the 2x option it is generated at half that size, so multiples of
  64) whose generated size must stay within 600,000 pixels (256-1344 per
  side) - or, on a Mac with 64 GB of memory or more, or on an M5 with 24 GB
  or more generating from the int8 cache, within H3's released 768x1344
  (1,032,192 pixels), so 1344x768 is generated natively (on a 24 GB M5 it
  peaked at 13.1 GiB for 15 s; the limit there is time) - and
  show an estimate of the whole generation from this Mac's past runs,
  flagging one over an hour. Time grows about with the generated pixels:
  1 s at 20 steps took 107 s at 512x512, 207 s at 960x544 and 234 s at
  768x768 on a 24 GB M5.
- **Window**: a full-window preview with the prompt in a floating panel over
  it (Enter generates, Shift+Enter adds a line, Tab takes the suggested
  prompt; the panel collapses while generating, and clicking its prompt
  line opens it again), an advanced settings dialog (⌘,), named settings
  presets (the last one used is restored at launch), zoom by pinch or
  scroll wheel in the preview, and export that starts in Downloads and
  remembers the last folder. In full screen, the toolbar (project menu and
  title) hides so the preview takes the whole screen, and shows again when
  the pointer reaches the top edge.
- **int8 video VAE on M5**: the video VAE decoder's transformer linears run
  on the int8 TensorOps kernels, about 3x faster decode than F32 at 46 dB
  PSNR against it (`H3_VAE_INT8=0` restores F32).
- **Patch-edge smoothing**: the video VAE decoder turns each latent cell
  straight into its own 16x16-pixel patch, so the step between pixels is
  larger across patch edges (1.2-1.4x elsewhere's): a faint square grid,
  plain once sharpened. After decoding, only that excess jump at each
  edge is softened (a quarter of it), which makes the grid much fainter and brings
  decoded real video slightly closer to the original (+0.13 dB);
  `H3_VAE_DEBLOCK` sets the strength (0 turns it off).
- **Reference VAE tiles**: the decoder runs on the reference decoder's
  256-pixel tiles (with 64-pixel overlaps), and so matches MiniMax's
  reference decoder (diffusers) at about 85 dB in F32. Larger tiles (up to
  320 pixels, picked before for ~10% faster decoding) change the output
  (about 37 dB from the reference at 800x544) and show the 16-pixel patches
  as a staircase of blocks on dark edges. `H3_VAE_TILE_PIXELS` still picks
  another size.
- **Long reference videos in chunks**: the video VAE encoder runs each
  256-pixel tile with all of its frames at once, about 5.5 KiB per pixel
  per frame, so a 243-frame reference would need some 85 GiB for one tile;
  on a 24 GB Mac that stalled the system in swap until the watchdog
  restarted it. A clip that does not fit a third of the RAM
  (`H3_VAE_ENCODE_BUDGET_BYTES` sets another budget) is now encoded in
  chunks of frames, 16 at a time on 24 GB. The encoder is causal in time and
  normalizes each frame on its own, so each convolution carries its last
  two input frames into the next chunk and the latent is bit-identical to
  one pass. Clips that fit still take the one pass.
- **Still images through the video VAE encoder**: a reference image (and a
  first or last frame) is one frame, and each of the encoder's causal
  Conv3d layers puts two frames of zeros in front of it, so two of every
  three time taps multiplied zeros. These zero frames are now neither
  padded in nor convolved (`h3_gpu_conv3d_zero_front_f32`). The latent
  stays bit-for-bit the same (checked on the M5 at 256x256 to 1344x768, in
  both the Conv3d and the 2D-convolution encoder) and a 1344x768 image
  takes 8.9 s instead of 21.2 s (960x544: 4.8 s instead of 11.5 s).
  A Ref2VA run with six 1344x768 reference images (1344x768 x 22 frames,
  2 steps, SSD streaming) wrote the same frames byte for byte; its reference encode went
  from 125 s to 53 s and the whole run from 472 s to 392 s.
  `H3_ENCODER_STILL=0` convolves the zeros as before.
- **Video compression**: every video the app keeps (generated, joined,
  enlarged, imported) is HEVC at a constant quality: General Settings > Saved Quality,
  Quality of Saved Videos, Standard (0.85), High (0.90, the default) or
  Highest (0.95). Bright, smooth skin needs High: at 0.85 a 768x768
  close-up got 2.2 Mbps and its 16-pixel blocks showed, at 0.90 6.4 Mbps
  (as much as the old H.264) with fewer than H.264 had. Files say their
  colours are BT.709; left unsaid, a decoder taking BT.601 shifted red and
  green by about 3 levels in 255. H.264 at an
  average bitrate (5 bits a pixel, at least 9.5 Mbps) gave dark scenes
  about a fifth of it - 2.0 Mbps for a dark 1920x1088 clip - and they broke
  into 8-pixel blocks; HEVC there took 2.4 Mbps and came 0.8 dB closer to
  the uncompressed frames, and on a bright 1600x1088 clip 5.7 Mbps instead
  of 8.0 at 0.5 dB closer (at 0.85). Export can make an H.264 copy for
  players without HEVC ("Export as H.264"), and re-encodes it, or a copy
  with the AI label, at its own Export quality: written at a constant
  quality too
  (3.4 Mbps for the dark clip, 0.5 dB below the HEVC master), as
  AVFoundation's H.264 preset starved it again (1.7 Mbps). Videos made
  before this stay H.264 and are exported as they are. The engine's own
  default for `libh3.a` callers is still H.264 (`h3_params.video_hevc`).
- **Model manager**: register and switch between several H3 checkpoint
  directories and LoRA files instead of one fixed path, and download
  FL2VA/Ref2VA directly from Hugging Face with no external dependency (no
  Python/huggingface_hub) — a plain resumable URLSession downloader,
  offered automatically on first launch. See
  [ModelDownloader.swift](../native/H3Spike/Sources/H3cApp/ModelDownloader.swift).
- **Embedded local API**: a plain HTTP/JSON API on `127.0.0.1`, served by
  the app itself over raw POSIX sockets (no Network.framework, no
  third-party server), driving the exact same job/engine state as the
  window. See [API](API.md#api).

## How joined generation works

Joined generation repeats "continue the previous video" and joins the
results at their overlaps. Continuing is in the engine ([h3_conditioning.c](../src/core/h3_conditioning.c), called from [h3.c](../src/core/h3.c)); the
chain and the joining are in the app
([Continuation.swift](../native/H3Spike/Sources/H3cApp/Continuation.swift),
[ChainGeneration.swift](../native/H3Spike/Sources/H3cApp/ChainGeneration.swift)).

1. **Keep the latents.** Every generation saves its latents, as they were
   before decoding, to a `.h3lt` file (`h3_params.save_latent_path`): a
   9-int32 header (`H3LT`, version, sizes, frame count) followed by the F32
   video latent `[24,T,H,W]` and the normalized audio latent `[32,2,T]`
   (about 3.6 MB for 5 s at landscape medium). Nothing is re-read from a
   rendered video, so joining doesn't cost picture quality.
2. **Pin the last 22 frames.** A continuation takes the previous clip's last
   22 frames (7 latent steps, about 0.9 s) and places them, one latent step
   at a time, as conditions at the first 22 frames of the new clip, held for
   the whole generation (`continue_latent_path` / `continue_frames`,
   `h3_continuation_plan`). This extends FL2VA's first/last-frame
   conditioning to frames in between: each step sits at its own frame's time
   (text length + frame x 5/3). The last frame keeps its original formula, so
   generations without a continuation are unchanged (a first-image video was
   checked bit-identical, picture and sound). A continuation is an FL2VA
   generation, so it needs FL2VA and its cache only, not Ref2VA (unless the
   first clip uses references).
3. **Carry the sound.** The previous clip's sound for those 22 frames (37
   audio latent steps, about 0.92 s) is placed on the new clip's timeline so
   that it ends where the pinned frames end, snapped to the new clip's 40 Hz
   audio grid. With lip sync, the sound is the audio file itself, so no sound
   is pinned.
4. **Join at the overlap.** A continuation's first 22 frames come out nearly
   the same as the previous clip's last 22. Joining lays the clips on two
   alternating video and audio tracks in AVFoundation and, over those 22
   frames, ramps the picture's opacity and the volume from one to the next
   (`JoinedVideoExporter`). Clips sit on a whole-frame grid, and the shift
   from snapping the carried sound to the audio grid (up to 8.3 ms, depending
   on the previous clip's length) is compensated; the joined-generation clip
   lengths (175 and 124 frames) are ones with no shift.
5. **Run the chain.** Joined generation picks the number of clips for the
   length (each adds its length minus 22 frames; the last is shortened to fit
   what is left) and repeats steps 2-4 with the seed going up by one per clip.
   With lip sync, the audio's start moves on by (frames - 22) / 24 s per clip.

Measured on a 24 GB M5 at landscape medium:

- Over the 22-frame overlaps the pictures differed by about 3/255 on
  average; the overlapping sound correlated at 0.86-0.93 for generated sound
  and above 0.99 with lip sync.
- A continuation takes about 20% longer than a new clip (446 s against 364 s
  for 5 s), for the pinned conditions.
- 15 s from three clips took 23-25% less time than one 362-frame
  generation.
- Each clip only sees the last 0.9 s or so before it, so over many clips the
  scene can drift slowly (for example, a sunset gradually coming into view).

### Implementations this follows

The way of continuing and joining follows the ideas of these ComfyUI
implementations. None of their code is used: the ideas were implemented
independently in this repository's engine (C) and app (Swift).

- [ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context)
  (NikoDemon80, GPL-3.0): pin the previous clip's last frames, one per
  condition, at the head of the next clip, and place its tail sound at the
  same time. Its author reports that placing the sound on the timeline
  turned a similar-but-not-continuing sound into one that carries on.
- The "H3 Motion Context Clip Stitcher" in
  [ComfyUI-noEmbryo](https://github.com/noembryo/ComfyUI-noEmbryo)
  (noembryo, MIT): decode saved latents one clip at a time and crossfade the
  overlap (22 frames or another whole number of latent steps), picture and
  sound.
- The workflow combining them,
  [Endless MiniMax H3 (with Endless LipSync)](https://civitai.com/models/2909076)
  (NikoDemon80, Civitai): long videos together with lip sync.

## Compute modes

The DiT's ~37 GiB of BF16 weights have to be served to the GPU somehow every
generation. Three mutually exclusive modes exist, all selectable from the
app's compute-mode picker (or the API's `compute_mode` field):

| | Int8 attention cache | Resident | SSD streaming |
|---|---|---|---|
| App / API value | Fast, int8 cache / `attentionCache` | Resident, no cache needed / `resident` | Memory-saving, SSD streaming / `ssdStreaming` |
| Setup | A one-time cache build (the app offers this in-window when needed; ~28s per checkpoint, writes an ~18 GiB int8 cache file) | None to disk — quantizes in place at load time instead (same ~28s cost, paid again on every launch/model switch) | None — reads the checkpoint as-is |
| Speed | Fastest measured path | Comparable to the cache path (no per-step disk I/O either) | Slower; a 22-frame/512-square clip measured 141s vs. ~78s for the cache path (both 20 steps) |
| Memory | int8-quantized weights streamed in double-buffered slots | Every DiT block resident at once — ~18 GiB int8-quantized on a tensor-capable GPU, or the full ~37 GiB BF16 otherwise | Only 2 DiT blocks resident (~2 GiB tracked storage) at a time |
| Requires | M5-class GPU (Metal 4 TensorOps / int8 path) | Any Apple Silicon GPU (falls back to BF16 residency without tensor hardware) — meant for a Mac with memory to spare | Any Apple Silicon GPU |
| LoRA | Yes | Yes | Yes |

Full detail on the cache format — versioning, `model_kind`/`model_id`
mismatch guards — is in [h3_attention_cache.c](../src/model/h3_attention_cache.c). A
cache can also be built as a standalone step with
`build_attention_cache <FL2VA/transformer dir> <output file>` (`make
build_attention_cache`), or pointed at a model root to build both FL2VA and
Ref2VA caches in one pass.

#### Curve-form AdaLN (experimental, `H3_ADALN_CURVE`)

About 24 GiB of each DiT checkpoint is AdaLN: per block, a [96768, 2688]
projection of `silu(time embedding(t))`. Its only input is the scalar
timestep, so the inputs lie on one smooth curve. `build_adaln_curve
<transformer dir> <output file>` (`make build_adaln_curve`, ~7 s) projects
that curve onto a 32-dimensional basis and stores each projection as
[96768, 32] plus a 4097-point table of the curve's coordinates — a 611 MiB
file, the same layout as ComfyUI's curve-form ("pruned") checkpoints. With
`H3_ADALN_CURVE=<file>` the engine builds the AdaLN schedule from it in
~0.01 s instead of reading the dense projections (~8.5 s).

On the released FL2VA checkpoint, across all 51 projections and the
schedules the app uses, the curve-form values are as close to an exact
float64 computation as the dense BF16 path is (relative L2 1.5–1.7e-3 for
both, which is BF16 rounding). They are not bit-identical, so the same seed
gives a slightly different video. A curve file records the fingerprint of
the transformer it was built from and is refused for any other (build one
each for FL2VA and Ref2VA). For now this saves time, not disk space: the
dense weights stay in the checkpoint until the planned import packs drop
them.

The app uses it by default in every compute mode (General Settings > Generation:
"Speed up the condition computation with an approximation"). The first generation
with a model builds `adaln_fl2va.curve` or `adaln_ref2va.curve` next to that
model's int8 cache (~7 s, shown as "Preparing the computation (first time
only)"), rebuilds it if the weights change, and falls back to the dense
projections if it cannot be built.

Both an unbounded generation duration *and* an oversized reference video push
against the same ceiling here — see the next section.

### Library-level configuration

The engine itself (`h3_dit.c`) reads a number of environment variables
directly — `H3_ATTENTION_CACHE`, `H3_ATTENTION_CACHE_DIR`, `H3_INT8_STREAM_MLP`,
`H3_QWEN_PREFETCH*`, `H3_ZERO_COPY_WEIGHTS`, `H3_VAE_TILE_PIXELS`,
`H3_VAE_INT8`, `H3_DIT_COMMAND_BLOCKS`, `H3_PROFILE`, and a long tail of
`H3_DISABLE_*`/`H3_USE_SLOWER_*`-style A/B diagnostic switches. These apply
to anyone linking `libh3.a` directly; the app itself doesn't rely on them
for normal use; it drives the same underlying options through its own UI
and `H3GenerationParams`. They're documented at their point of use in the
source (start from [h3_dit.c](../src/model/h3_dit.c), [h3_gpu.m](../src/gpu/h3_gpu.m), and
[h3_attention_cache.c](../src/model/h3_attention_cache.c)).

### How the full attention is executed (issue #2)

The DiT's full attention (bf16, 56 heads, every token of the clip: about
17k rows for 5 s at 960x544, 37k at 1344x768) is one MPSGraph
`scaledDotProductAttention` call on the machine this project is developed on
(Apple10 GPU, macOS 26), where it is validated up to 37k rows. An M2 Max on
macOS 15.8.2 aborted inside that op's encode (`EXC_CRASH (SIGABRT)`,
`GPU::ScaledDotProductAttentionOpHandler::encodeNDArrayOp` under
`h3_gpu_sdpa_bf16`) on the DiT's first block, after the text encoder's small
bf16 SDPA calls had run. Without the full crash report the assertion is not
known; the pattern fits a build that materialises the `[56, S, S]` score
matrix (tens of GB) and trips an MPSNDArray size limit. So `h3_gpu` picks the
execution before the first call (`h3_gpu_set_sdpa_mode`, `h3_gpu.h`):

- **full**: the one call above. Chosen automatically on an Apple10 GPU
  running macOS 26 or later.
- **chunked**: the same attention in pieces - a group of heads at a time,
  or one head and a block of query rows when one head's score matrix is
  still above the budget (1 GiB by default). Each piece is a complete
  softmax over all keys, so nothing is renormalised and the result is the
  same computation; the pieces address contiguous head-major ranges of
  Q/K/V and of the output through MPSNDArray buffer offsets, row-major
  inputs are transposed into a head-major scratch once per call (as the
  one-call graph does internally), and the result is transposed back when
  rows are wanted. Chosen automatically everywhere else (M1 to M4 on any
  macOS). On the M5 it is as fast as the one call at 18k rows (0.84 s vs
  0.93 s per call, 56 pieces of one head) with a smaller footprint (2.3 GiB
  vs 4.7 GiB for the probe process) and matches it to bf16 rounding
  (max 0.001).
- **explicit**: chunked, with the attention written out of MPSGraph
  matmul / f32 softmax / matmul instead of the fused op, for a machine where
  that op itself misbehaves. About 3.5x slower; diagnostic only.

`H3_SDPA_MODE=full|chunked|explicit` and `H3_SDPA_SCORE_BYTES=<bytes>`
override the choice (diagnostics; the app is meant to choose right on its
own), and `H3_SDPA_LOG=1` prints, once per distinct call, the OS, GPU,
family, mode, dtype, batch, sequence lengths, heads, head_dim, layouts,
piece plan and buffer sizes. The batched SDPA calls (SwiftVR's windows)
are small and keep the one-call graph. The text encoder's causal attention
(Qwen, 64 query heads over 8 KV heads) has its own kernel up to 7,936
tokens; past that, a long reference prompt used to reach the same one-call
MPSGraph op, with an S x S mask. Outside **full** that fallback now runs in
pieces too (`h3_gpu_gqa_causal_graph_bf16`): one KV head's eight query heads
and a block of query rows per piece, keys only up to the block's last row,
and the causal mask built inside the graph from coordinates. On the M5
forced to pieces it took 0.25 s per call at 8,200 tokens (one call 0.20 s)
and 0.50 s at 16,384 (one call 0.80 s), with 1.07 and 1.94 GiB of probe
footprint, and matched the one call to 0.0005; `./h3_sdpa_tests --probe-gqa
9152` runs such a shape.
Up to 7,936 tokens the kernel itself used to hold each score row in
threadgroup memory, which at a few thousand tokens leaves room for one
threadgroup per GPU core, and it loaded every key and value once per query
head. It now keeps the score rows in a 256 MiB device scratch (batches of
query rows) and runs the eight query heads of one KV head in one thread,
each with the same keys, fma order and 128-wide reductions as before
(`h3_gqa_causal_group_bf16`; `h3_gqa_causal_rows_bf16` for other head
ratios), so its output is bit-for-bit the old one's: `tests/test_sdpa.c`
compares every value. Per call at 64/8 heads on the M5: 2.1x faster at 64
tokens, 2.7x at 1,000, 4.0x at 3,428, 6.8x at 6,416 (6.89 s to 1.01 s) and
8.8x at 7,900. A Ref2VA run with six 1344x768 reference images (6,104 Qwen
tokens, 1344x768 x 22 frames, 2 steps, SSD streaming) wrote the same frames
byte for byte; its text encoder went from 333 s to 75 s and the whole run
from 728 s to 469 s, with 0.25 GiB more peak memory (11.41 vs 11.15 GiB).
`H3_GQA_ROWS=0` restores the old kernel for comparison.
`tests/test_sdpa.c` (`make h3_sdpa_tests`) checks every mode and layout
against a CPU reference, and `./h3_sdpa_tests --probe 18432 56 128` runs the
real shape in the three modes, the one-call path last, so a machine that
crashes there shows it after the chunked numbers. Whole generations on the
M5 (960x544, 49 frames, 4 Turbo steps, 8887 tokens): the int8-cache path
took 169 s in both modes (DiT 114 s vs 110 s), the non-M5 emulation
(`H3_NAX=0`, SSD streaming, the path an M2 takes) 313 s vs 314 s with the
DiT's peak 4.42 vs 4.90 GiB (the head-major scratch); at that shape the
chunked attention output matches the one call to 0.0005 (one bf16 ulp) in
both layouts. The finished videos still differ (PSNR 17 to 24 dB between the
modes) because a 4-step Turbo run amplifies ulp-level differences over 200
attention calls - the same size of difference as between the int8-cache and
bf16 paths (21.7 dB). **Not yet confirmed on the reporting machine** (M2 Max,
macOS 15.8.2); see the issue.

## Speed modes

Independent of the compute mode, the advanced settings (or the API's
`speed_mode`) choose how much the engine approximates:

| Mode | Engine settings | DiT phase, 512x512 / 124 frames (5 s) / 20 steps on M5 |
|---|---|---|
| Standard (`quality`) | exact; whole-velocity `reuse` as set (default 2) | 557 s at reuse 1 |
| Fast (`fast`) | transformer core reused over 4 steps, `reuse` 1 | 204 s (~2.7x) |
| Fastest (`fastest`) | fast + token reduction | 189 s (~2.9x) |

Both faster modes change the sampling trajectory, so the same seed gives a
different composition than standard. Core reuse scales with the step count
(steps / 5, at most 4), so a 4-step Turbo LoRA run effectively keeps only the
token reduction. The engine won't combine core reuse with a whole-velocity
`reuse` above 1, so the presets run at `reuse` 1; the stored `reuse` setting
is kept and applies again under standard.

All modes use all 50 DiT blocks. Up to 0.2.0 the faster presets also skipped
5 gate-ranked blocks (45 of 50); that broke the audio (loud broadband noise
with tonal bands), so 0.3.0 dropped it. The block count is still available
on its own as the layer count in the advanced settings (35–50, default 50,
the API's `dit_layers`), with a warning that fewer blocks can break the
audio. The blocks left out are now the ones HyperFlow H3 Flash, a
distilled H3, removed (6, 21, 22) and then shrank the most (8, 12, 23, 9,
11, 4, 7, ...), instead of the smallest gates: at 47 layers the audio
stayed like 50's on the regular model and with pi-H3, where gate rank
already made it noisy; at 45 both broke it, gate rank far worse
(`H3_DIT_LAYER_POLICY=gate` restores the old order; docs/plans/PI_H3_PLAN.ja.md
8.14).

The order to leave them out in can also be H3-Tiny's (the advanced
settings' order to leave out, the API's `dit_layer_order`: `h3tiny`).
H3-Tiny, a 17B pruning of H3, measured how much each block changes the
video and audio tokens; this order leaves out its least influential blocks
first and keeps the twelve the audio depends on most: 10, 7, 9, 11, 8, 13,
15, then 6 at 42 layers (the eight H3-Tiny 17B removes), then 16, 14, 12,
21, 19, 20, 24. In the scenes tried (a cat, ambient sound, two people
talking, a violin, reference pictures; pi-H3 4 and 2 steps and the
regular model), HyperFlow's order at 42-43 layers broke the background
sound, while H3-Tiny's kept the audio down to 42 layers. At 42 both orders
showed the second of two reference pictures as it is in pi-H3 2-step and
the regular model; 43 layers (6 still in) kept them. 40 layers broke the
audio with either order. The denoising was about 15% shorter at 42-43
layers (docs/plans/H3_TINY_PLAN.ja.md 2-3).

### Fast mode (experimental)

Fast (int8) under Attention (experimental) in the advanced settings (the
API's `fast_attention`) runs the DiT's attention through
[ccv](https://github.com/liuliu/ccv)'s int8 attention kernel with BF16 input
and output instead of the engine's own path. It is off by default and shown
only when available: the app must be built with ccv linked in (the release
`.dmg` is; see [Native app](BUILD.md#native-app)) and the GPU must have neural matrix
accelerators (M5). Requesting it elsewhere is an error, never a silent
fallback.

Measured on an M5 with 24 GB at 768x768, 15 s, 20 steps, seed 7 (command-line
driver): 13727 s → 9506 s (1.44x, 70 min saved), peak footprint 21.09 →
22.35 GiB. The gain grows with canvas size and clip length and is about nil
at 256x256; it also applies on top of the speed presets (see the table
below). The same seed gives a different video than standard. Side-by-side
checks on several prompts and seeds found no consistent quality loss, which
is not a proof of equal quality.

### Sol-Attn (experimental)

Sol-Attn (sparse) under Attention (experimental) (the API's `sol_attention`)
runs the DiT's attention through ccv's int8 Sol (block-sparse) kernel
(`NAInt8SolAttentionKernel`): blocks of 64 tokens are compared through
summaries, and distant ones that matter little are approximated by them. As
pi-H3's publishers do, the first 2 blocks keep the usual path and the rows
before the video (text, conditions, audio) are never approximated. Sparsity
is ccv's threshold `tau`: Faster is 0.5, Fastest 1.0 (the API's `sol_tau`).
It needs what fast mode needs and cannot be combined with it.

Measured on an M5 with 24 GB, pi-H3 in 2 steps with the pixel head at
864x480 and 124 frames (command-line driver with the app's settings, one run
each): 137.3 s → 101.3 s (0.5) and 94.7 s (1.0), about 1 GB more peak
memory. In two scenes the pictures held, with no visible block seams, but the
composition changed from standard and the audio came out 4 to 8 dB louder.

Without pi-H3 (through the app's API, int8 attention cache, 20 steps,
`reuse` 2, the cat prompt, seed 7, 5 s, one run each), denoising took:

| Size | Standard | Fast (int8) | Sol 0.5 | Sol 1.0 |
|---|---|---|---|---|
| 512x512 | 307.4 s | 296.3 s (-4%) | 256.9 s (-16%) | 246.4 s (-20%) |
| 960x544 | 861.6 s | 749.8 s (-13%) | 654.0 s (-24%) | 541.6 s (-37%) |

At 960x544 the peak memory went from 4.71 GiB to 6.89 GiB (the FP16 Q/K/V
and output handed to Sol plus ccv's scratch, which grow with the token count;
the memory plan does not count them). The pictures held with no seams, at
16 to 20 dB PSNR against standard, about as far from it as fast mode. The
audio came out about 10 dB quieter at 512x512 and about the same at 960x544,
so the louder audio seen with pi-H3 is not a general effect. Clips of 10 s or
more, image inputs, SSD streaming and the speed presets have not been tried
with it. The details are in sections 8.15 and 8.15.1 of
[`docs/plans/PI_H3_PLAN.ja.md`](plans/PI_H3_PLAN.ja.md) (in Japanese).

### Measured generation times

A grid run through the app's API on an M5 with 24 GB (2026-10-02/03): square,
int8 attention cache, 20 steps, the prompt "A cat playing with a ball of
yarn.", seed 7, one run each, wall time from request to finished file.
Standard ran at the default `reuse` 2; fast and fastest at `reuse` 1 with
core reuse 4. Each cell is fast mode off / on.

| Size | Length | Standard | Fast | Fastest |
|---|---|---|---|---|
| 256x256 | 5 s | 1:34 / 1:39 | 1:08 / 1:09 | 0:58 / 0:58 |
| 256x256 | 10 s | 2:54 / 2:54 | 1:48 / 1:48 | 1:28 / 1:28 |
| 256x256 | 15 s | 4:24 / 4:19 | 2:44 / 2:44 | 2:08 / 2:08 |
| 512x512 | 5 s | 5:59 / 5:39 | 3:44 / 3:29 | 2:44 / 2:38 |
| 512x512 | 10 s | 15:56 / 13:35 | 9:25 / 8:10 | 6:14 / 5:39 |
| 512x512 | 15 s | 30:08 / 24:27 | 17:16 / 14:10 | 11:05 / 9:25 |

- The presets help more the larger and longer the clip: against standard,
  fast is 1.4–1.75x and fastest 1.6–2.7x faster.
- Fast mode does nothing at 256x256 (5% slower at 5 s standard). At 512x512
  it saves 3–7% at 5 s, 9–15% at 10 s and 15–19% at 15 s, presets included.
  The fastest setting for a 15 s 512x512 clip, fastest + fast mode, took
  9:25 against 30:08 for standard.
- Time grows roughly in proportion to length at 256x256 (1 : 1.9 : 2.8 for
  5/10/15 s) and faster than that at 512x512 (1 : 2.7 : 5.0 for standard).
- Swap stayed between 559 and 715 MiB across all 36 runs: 512x512 at 15 s
  fits in 24 GB.

## LoRA

Adapters are never fused into a cache file. [h3_lora.c](../src/model/h3_lora.c) reads
each file once per generation, maps its tensors onto the engine's own
weight layout (ComfyUI and diffusers store attention q/k/v contiguously,
the official checkpoint interleaves them per head; diffusers also swaps
the two halves of the SwiGLU `fc1`), and concatenates the stack along the
rank. Whenever a block's weights reach the GPU — once at load for resident
weights, every step for streamed ones (int8 cache, SSD) — one matmul per
projection adds `Σ strength_i · alpha_i/rank_i · B_i A_i` in place. The
delta is far below one int8 or BF16 step, so it is added with stochastic
rounding (round-to-nearest would silently drop most of it); the rounding
noise is deterministic, so the same seed reproduces the same video.

Covered: `qkv`, `out`, `fc1` and `fc2` of the 50 DiT blocks and the 2
token-refiner blocks. Anything else in a file (`adaln_proj`, `final_layer`,
…) is ignored, and the model manager shows how many such tensors there
were. Measured on M5 at 512x512 / 39 frames / 4 steps: the lightx2v Turbo
LoRA (rank 128, all 50 blocks) adds about 1.8 s per step with the int8
cache (7.5 → 9.3 s) and about 2 s with SSD streaming (11.9 → 13.9 s); stacking a
second, rank-16 LoRA on top costs nothing measurable. Its diffusers and
ComfyUI releases produce bit-identical videos.

### Step rule and audio shift

The engine normally steps with the official pipeline's Euler rule. Some
few-step distillations are trained with the **re-noise** rule instead — the
rule of ComfyUI's `lcm` sampler, which LCM/DMD-style adapters usually
recommend: at every step the model's velocity gives a clean-latent
prediction `x0 = x + σ·v`, and the next step starts from fresh noise at the
next sigma, `x = (1 − σ_next)·x0 + σ_next·ε`. The noise comes from a hash of
the seed, the step and the element, so the same seed still reproduces the
same video (`h3_params.sampler`; [h3_host.c](../src/core/h3_host.c),
`h3_renoise_bf16` in [h3_shaders_blocks.metal](../src/gpu/h3_shaders_blocks.metal)). Re-noise
evaluates every step, so denoiser reuse runs at 1 with it. Some adapters
were also trained with another audio sigma shift than the engine's 3
(`h3_params.audio_sigma_shift`).

Each LoRA in the model manager has both settings:

- **Step rule**: 自動 (auto), Euler or re-noise. Auto uses what the file's
  metadata declares and is Euler otherwise; nothing is guessed from file
  names. Today only DMAD's files declare it (their `sampling` metadata
  says "re-noise step rule" and "audio shift 2"); for any other adapter,
  set it from the publisher's instructions.
- **Audio shift**: empty means the metadata's value, else the default 3.

If any enabled LoRA asks for re-noise, the job uses it; the first audio
shift in stack order wins. The used-settings summary and each project
video's record show both.

A pi-H3 adapter's audio shift defaults to 12, the video's, not to 3. Its
publisher's pipeline (LakonLab) puts the audio on shift 3, but there the
released adapters' audio predictions break at the low last audio sigmas
(0.62 in 2 steps, 0.36 in 4) into a loud rumble under 100 Hz, with or
without the pixel head and at 672x384 as at 1344x768. On the video's sigmas
the noise floor came out 20-30 dB lower at 4 steps in every scene tried,
close to 20 steps, with the same composition and motion; at 2 steps it came
out 16-25 dB lower in four scenes, and in a fifth (512x512, 3 s) the rumble
stayed. Setting the entry's audio shift to 3
gives the publisher's timing back. Details in
[`docs/plans/PI_H3_AUDIO.ja.md`](plans/PI_H3_AUDIO.ja.md) (in Japanese).

Compared on M5 at 448x256 and 672x384, 5 s, 4 steps, 3 prompts x 2 seeds
(DMAD with re-noise and audio shift 2 against the lightx2v Turbo v1.2 LoRA
with Euler): both take the same time. Turbo gives clearly more detail; it
also showed colored flare blobs or garbled burned-in captions in 4 of 12
videos, where DMAD showed none, but DMAD's music came out 6-11 dB quieter.
Run with Euler instead, DMAD looked dull and soft — use the rule an
adapter was trained with. Turbo is an Euler adapter; with re-noise it
showed ghosting.

## Reference-conditioning cost: why a bigger reference is not free

A Ref2VA reference isn't encoded once and cached — the DiT re-attends to it
on every layer, every denoising step, alongside the main video/audio
latents. Since attention cost scales at least quadratically with total
token count, a larger or longer reference multiplies the cost of the
*entire* generation, not just a one-time encoding pass. Measured cases with
large/long references have taken 4+ hours to complete (correctly, but
slowly). The memory-aware sizing described above reduces the risk of an
extreme case but doesn't change this scaling.

**If a generation with references is unexpectedly slow**: use a
smaller/shorter reference, fewer denoising steps, or a higher `reuse`
value. An extreme case is refused outright with a clear error (a 512 MiB
attention-mask cap in the MPSGraph fallback path, see [h3_gpu_attention.m](../src/gpu/h3_gpu_attention.m))
rather than risking an out-of-memory crash.

### Checking a request before it runs

`h3_plan_generation` (h3.h) works out what a generation will take without
loading weights or decoding media, in about half a second: it reads each
reference's size and length, picks the canvas and frame count the
generation will use, counts the text encoder's and the DiT's tokens with
the same code (a generation warns if its own counts differ), and estimates
each stage's peak memory. `h3_generate` runs it first and refuses a request
whose verdict is "too large" before anything loads; `H3_PREFLIGHT=0` skips
that. The app shows the counts under the reference list and blocks the
Generate button on that verdict; `H3SPIKE_PLAN=1` prints them from the CLI.

- **Tokens.** A reference video adds `(W/32)*(H/32)` DiT tokens per 4
  frames and the same number of Qwen tokens per 24 frames; it is read at
  most as long as the output. The 243-frame 1120x640 reference that
  restarted a 24 GB Mac adds 42,700 DiT tokens and 7,700 Qwen tokens, so a
  256x256 output's DiT sequence grows from 5,522 to 55,922 tokens (Qwen's
  output becomes DiT rows too, image tokens included) and its DiT compute
  about 26 times.
- **Limits.** Qwen's own causal attention kernel takes at most 7,936 tokens
  (the limit of the original kernel's F32 score row in 32 KiB of
  threadgroup memory, kept so that longer prompts keep the results they
  had); past that an MPSGraph
  fallback runs, and past 16,384 tokens it refuses. The plan refuses those
  up front - before the reference video has been encoded for many
  minutes - and warns about the fallback. On an M5 with macOS 26 or later
  the fallback is one call and took only its mask and 0.25 GiB more
  (7.84 GiB at 9,261 tokens); elsewhere it runs in pieces and is counted as
  1.1 GiB plus 36 KiB per token (1.3 GiB beyond the inputs measured at
  16,384 tokens on the M5 forced to pieces).
- **Memory.** Each stage is a fixed part plus a part per token, measured
  with `H3_MEMORY_TRACE=1` on a 24 GB M5 (GGUF import, SSD streaming, the
  app's `H3_QWEN_PREFETCH_DEPTH=1`) and checked against each stage's own
  allocations: the text encoder 4.8 GiB (1.8 GiB more per further layer
  read ahead, 0.5 GiB more after images or video) plus 253 KiB a token
  (176 KiB of its own buffers, the rest the vision outputs it injects and
  its output); Qwen's vision tower 1.5 GiB plus 39 KiB a patch of the
  largest image; the DiT 4.0 GiB plus 199.5 KiB a token (measured 190),
  or 126 KiB a token where its linears run in int8 (a GPU with tensor
  units, without SSD streaming or a HyperFlow checkpoint; measured 116
  with the int8 cache), and 64 KiB more a text row;
  the video VAE encoder its chunked estimate plus the decoded references
  (F32) and 0.6 GiB. Every measured run came in under its estimate. Past 85% of the RAM the verdict is "tight" (expect swapping); past
  125% it is "too large", since running out of swap is what restarted the
  Mac.
- **Time.** The DiT cost ratio, against the same generation without its
  references, counts projections per token and attention per pair of
  tokens (equal at 26,880 tokens). The app scales its
  denoising estimate by it and adds the reference video's VAE encode at
  14 µs per pixel-frame (measured on M5).
- **Measuring.** `H3_MEMORY_TRACE=1` prints each phase's peak footprint,
  sampled every 20 ms by a thread in the process. `H3_MEMORY_LIMIT_GIB=n`
  ends the process once its footprint passes n GiB: for measuring a job
  that might not fit, since a watcher in another process (`ps`) stalls
  once the Mac swaps hard.
- **Encoders in their own autorelease pools.** Measuring found each Qwen
  vision call (its own GPU and weights) leaving about 1 GiB of autoreleased
  Metal objects until the whole generation ended, about 11 GiB for the 11
  two-frame blocks of a 243-frame reference. The vision, video VAE, audio
  VAE and text encoder calls in `h3_generate` now run in a pool each
  (`h3_autorelease_push`); three vision calls in a row stay at 1.2 GiB.

### RefMods: saved reference latents

A RefMod (`h3_refmod.h`) is a `.safetensors` file holding what the
reference path would otherwise compute every time: the Ref2VA video VAE's
normalized latent of an image or video as F16 `[1,24,T,H,W]`, or the audio
VAE's as `[1,32,2,T]`, with a `refmod_meta` JSON string in the header
(name, kind, mode, latent size, source, format version). The format is
that of the ComfyUI node pack
[ComfyUI-MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod)
(MIT): single files of formats 2-4 and format-5 bundles (`ref_0..ref_N-1`
members) are read, and the files written here are format 4, so they load
there too. Nothing of that code is copied; the arithmetic was reimplemented
from its definitions and checked against PyTorch (`tests/test_refmod.c`,
`tools/dump_refmod_fixture.py`).

- **In the generation.** `H3_REFERENCE_REFMOD` is a reference kind with a
  `strength` and a bundle `member`. The planner and `h3_generate` read the
  file's header for its layout entry (`h3_refmod_reference`), count a
  member against the 9 images / 3 videos / 3 audio inputs by what it holds,
  and the reference rows are packed in request order with a RefMod's latent
  loaded and patchified where an encoded one would go; an audio member goes
  into the audio rows. The latent is exactly what this engine's own encoder
  produces (`h3_real_refmod_test` checks a Full RefMod's rows against the
  ordinary path to F16 rounding), so a Full RefMod of an image is that image
  as a reference at the RefMod's own canvas, minus the encode and minus
  Qwen's view of it. The canvas is the one difference: an ordinary image
  reference is sized to the output area (or capped at 2048 px with the
  "max" policy), a RefMod keeps the size it was made at (a 1024 px short
  side by default), so it can add more reference tokens than the same
  image would as an ordinary reference. Qwen gets a
  hidden presentation (`H3_PRESENTATION_HIDDEN`), no label and no vision
  span, and with no other visual the prompt alone is encoded on the Ref2VA
  text encoder. A generation whose only references are RefMods still runs
  the Ref2VA checkpoint. The same noise augmentation as for every Ref2VA
  reference row applies.
- **Strength.** 1 uses the stored latent. Below 1, as the upstream Apply
  node does, the latent is mixed toward a blurred copy of itself:
  `s*z + (1-s)*blur(z)`, where `blur` average-pools the latent to
  `(t, max(1,h/8), max(1,w/8))` and interpolates it back trilinearly
  (`align_corners=False`); an audio latent pools each series along time to
  `max(1,t/8)`. It is a blur, not an attention weight, and is computed in
  F32 here (upstream in F16).
- **Making one** (`h3_refmod_extract`, the "Save as RefMod…" sheet,
  `POST /api/refmods/extract`), with the upstream extractor's rules: the
  source is shrunk, never enlarged, to a short side of at most 1024 px in
  multiples of 32 (then up to a short side of at least 320), a video keeps
  `min(F,16)` frames spread evenly and snapped down to 17k+5 of them (fewer
  than 5: the first frame alone), and the Ref2VA VAE encodes it. **Full**
  stores that latent. The app and the API make Full RefMods only: in the
  tests of 2026-11-05 a compressed RefMod of a character kept only rough
  colours, so the choice was taken out (compressed files made elsewhere
  still load). The engine keeps upstream's compression, which the tests
  use. **Compressed** ("training" upstream) average-pools it
  to an even grid with 16 cells on the longer side (fewer tokens: a 1024-px
  image's 2048 become 256), rounds it to F16 and refines it with Adam (lr
  0.02, 500 steps by default) so that its trilinear upsample matches the
  full latent in mean squared error. That is the whole of the compression:
  no model is trained, nothing is learned about a person, and detail and
  motion are lost by it. Audio RefMods are always Full (up to 15 s, the
  reference-audio limit). Differences from upstream: frames are picked
  among the 24 fps frames the engine counts, and resizing is
  AVFoundation's, not Lanczos.
- **Stacking images** ("Stack Images into a RefMod…", `image_paths` in
  `h3_refmod_extract_params`, `"paths"` in the API) follows upstream's
  "stack" source, the form of the published identity RefMods (20-22 photos
  at 512 px, Full): 2 to 32 stills, each encoded on its own and joined
  along latent time, one frame per image, so the file is kind "video" with
  `latent_t` = the image count and source "stack". In Full the first image
  sets the canvas (short edge at most the cap, 512 by default here) and the
  others are scaled to cover it and cropped at the centre; compressed pools
  each image to the first image's grid and refines it against its own
  encoding. The real test checks that each stacked frame equals the single
  RefMod of that image.
- **Not implemented:** the upstream `copies`, retention presets, per-step
  strength curves, the experimental decode-and-show-Qwen path, stacking
  videos, and merging and masking several sources into one file. A bundle
  is read member by member; the app writes single files only.

## AI video super-resolution (SwiftVR)

"動画を拡大" has, next to the resize, MetalFX and Real-ESRGAN upscalers, the
engine's own implementation of SwiftVR (arXiv 2606.09516): a one-step video
restoration model built on Wan2.2-TI2V-5B with a small causal autoencoder
(the Restoration-aware Autoencoder, ReAE). The design and every measurement
are in `docs/plans/UPSCALE_PLAN.md`; the short version:

- **Weights.** Not bundled. The app downloads the 20 GB float32 safetensors
  from Hugging Face, pinned to the last revision of H-oliday/SwiftVR whose
  model card declared them under the Apache License 2.0 (`5e89ae51d1`,
  2026-09-24; the repository's later Research License keeps earlier
  Apache-2.0 releases under Apache-2.0 by its section 14, and the files are
  the same objects), into `~/Library/Application Support/H3cApp/Upscalers/SwiftVR`
  after the license notice. It refuses a listing whose object ids differ
  from the pinned ones, checks each downloaded file's SHA-256 against them
  (a file that differs is deleted), writes `H3VSR_PROVENANCE.json` and the
  Apache License 2.0 text beside the weights (`SwiftVRModel` in
  `SwiftVRModelSetup.swift`; UPSCALE_PLAN appendix A.5), and converts them once into an `.h3vc` cache: int8 (per-row scales,
  4.6 GB) on a GPU with tensor hardware (M5), BF16 (8.9 GB) elsewhere. The
  constant conditioning (timestep 1000, the fixed prompt's cross-attention
  keys and values) is precomputed into the cache, so none of the text or
  time embedders ever run. Once converted, the 20 GB original
  (`transformer/diffusion_pytorch_model.safetensors`) can be deleted: its
  fingerprint is written to `transformer/H3VSR_REMOVED` first, and the cache
  is then checked against that record instead of the file
  (`h3_vsr_remove_original_weights`). Running reads only the cache and the
  small files (config.json, the ReAE, the prompt embedding), so the output is
  the same byte for byte. Converting again needs a new download.
- **Pipeline.** The input is bilinearly resized to the target, padded to a
  multiple of 32, encoded by the ReAE (16x spatial, 4x temporal, 48
  channels) in chunks of 28 then 24 frames with the autoencoder's state
  carried across chunks, restored by the 30-block DiT in a single pass
  (`z_hq = z_lq - v`), and decoded. The DiT's self-attention is the
  mask-free shifted-window scheme (16x16 token windows, full temporal
  extent, alternating half-window shifts); only each window's owned rows run
  as queries. Chunks follow the reference protocol exactly (the last chunk
  pads to 4k+1 frames and prepends the previous chunk's latents), so the
  output matches the official implementation: 51 dB on the restored latents
  and 48 dB on the 8-bit frames (int8; 60 and 51 dB on BF16) against a
  float32 run of the authors' code.
- **Kernels.** The DiT runs on the same int8/BF16 TensorOps linears as the
  generator; the FFN's 14336-wide reduction runs as two K-contiguous halves
  with the GELU fused into the quantization. The ReAE's 3x3 convolutions and
  MemBlocks run as tap-accumulated `matmul2d` products on a padded BF16
  "grid" (`h3_vsr_tapconv_bf16_nax`), the rest of its layers on small grid
  kernels; on Macs without tensor hardware it falls back to F32 MPSGraph.
- **Output matching.** Each chunk's decoded frames are shifted per channel
  so their means equal the input's (the model's output is about 3/255
  brighter, uniformly; `color_match` in `h3_vsr_open_params`, off for the
  parity test). The method "SwiftVR 4倍で生成してから縮小" (`swiftVRFourX` in the
  API) restores at 4x and shrinks the frames with the standard resize
  (`HalvingChunkScaler`): on soft sources it was
  preferred to a direct 2x in a blind comparison (`docs/plans/UPSCALE_PLAN.md`
  appendix A.3), at about four times the time.
- **Tiles.** When a chunk's estimate (weights + about 150 KB per token +
  about 1.5 KB per output pixel + the F32 frames) passes 90% of the GPU's
  recommended working set, the engine splits each frame into equal tiles
  on the 32 px grid (overlapping by at least 128 px), restores every tile
  with its own ReAE state and DiT pass, and blends them with linear ramps
  across the overlaps (`h3_vsr_tile_plan`, `h3_vsr_tile_weights`, the
  kernel `h3_vsr_tile_accumulate_f32`). The fewest tiles whose estimate
  fits are used. 544x960 to 4x (2176x3840) becomes 2 x 2 tiles of
  1152x1984 on a 24 GB M5: about 44 s for the first chunk, then about
  40 s, peak resident 16.0 GiB (about five times a direct 2x).
  `H3_VSR_TILES=CxR` forces a grid and `H3_VSR_TILE_OVERLAP` another
  overlap, for measuring.
- **Cost (M5, 24 GB, int8).** 960x544 -> 1920x1088: about 8.2 s per 24-frame
  chunk (ReAE encode 0.5, DiT 6.2, ReAE decode 1.7), about 40 s for a 5 s
  clip, resident GPU memory about 10 GiB. 384x272 -> 768x544: about 4 s per
  chunk. Progress is reported per DiT block and 中止 lands at a block
  boundary. SwiftVR is refused while a generation, cache build or import is
  running, since it needs the whole GPU.
- **Tools.** `build_vsr_cache` converts weights from the command line;
  `tests/test_real_vsr.c` checks the engine against a dump of the official
  implementation (`tools/dump_swiftvr_fixture.py`); `h3_vsr_bench` times the
  stages of a chunk.

## Frame-by-frame AI restoration (SeedVR2)

The "SeedVR2" method of 動画を拡大 is the engine's own implementation
(`h3_seedvr2.c`) of SeedVR2-3B, ByteDance Seed's one-step diffusion
restorer, written against mflux's MLX implementation and checked stage by
stage against it. Design notes and measurements are in `docs/plans/UPSCALE_PLAN.md`
appendix A.7; the short version:

- **Weights.** The MLX affine 8-bit export (`mlx-community/SeedVR2-3B-mlx-int8`,
  pinned revision, SHA-256 checked, Apache License 2.0 upstream and declared)
  is read directly: the engine dequantises every linear to BF16 on the GPU
  at load time (about 1.5 s, 6.5 GB resident); the VAE's F16 weights become
  F32 on the MPSGraph path or tap-major BF16 on the TensorOps path. There is
  no cache file and no conversion step. (Quantising the transformer again
  to per-row int8 was measured and left off: 0.8 s faster per frame but
  41.8 instead of 52 dB against the reference; `H3_SV2_INT8=1` turns it on.)
- **One frame at a time.** The video model is run as the reference runs it
  on images (T = 1): the input frame is resized to the output size with
  PIL's bicubic, padded to multiples of 16, encoded by the causal 3D VAE
  (every temporal tap of a causal convolution sees the same frame, so each
  folds into one 2D convolution), the 32-block transformer predicts the
  velocity once at t = 1000 from [noise, latent, mask] with the fixed text
  embedding, `z = noise - v` is decoded, cropped, and colour-matched to the
  input with the reference's wavelet + L*a*b* histogram transfer. The noise
  is the same for every frame of a video (one seed), which keeps the
  redrawn detail stable from frame to frame.
- **Attention.** The transformer's windowed attention (3×3 windows over the
  token grid resized to 45×80, shifted by half a window in odd blocks, the
  58 text tokens appended to every window) is laid out once per video:
  windows of equal length are batched, q/k are RMS-normalised per head and
  rotated (window-relative 3D RoPE) by one kernel, and the text tokens'
  outputs are averaged over the windows.
- **VAE on tensor hardware.** On an M5 the VAE runs on the ReAE's padded
  BF16 grid: every convolution is `h3_gpu_vsr_tapconv_bf16` (9 taps for
  3×3, 1 for 1×1, the residual added inside; the stride-2 convolutions as
  the stride-1 result at the odd positions), GroupNorm + SiLU in three
  chunked passes on the grid (`h3_sv2_grid_gn_*`), the Upsample3D shuffle
  on the grid; only the two attention blocks go through the F32 path. The
  transformer's text stream runs on 128 rows and the MLP as two linears
  around the SwiGLU kernel, so all its linears take the direct TensorOps
  kernel. `H3_SV2_VAE_F32=1` keeps the F32 MPSGraph path (every Mac without
  tensor hardware uses it).
- **Numbers (M5 24 GB).** Against the MLX reference on a 512×288 frame:
  encoder latent 40.6 dB (45.7 on the F32 path), decoder 59.4 dB (67.6),
  the whole frame 51.5 dB (bf16 rounding; the reference itself runs fp16).
  672×384 → 1344×768: 4.1 s per frame (encode 0.7 s, transformer 1.9 s
  GPU-bound, decode 1.2 s), peak live GPU memory 9.5 GiB; 960×544 →
  1920×1088: 10.3 s per frame, 12.7 GiB. The F32 path on the same GPU: 6.1 s
  and 10.9 GiB at 1344×768. The MLX-Swift port measured in appendix A.6
  takes 19.6 s per frame on the same input.
- **Switches.** `H3_SV2_TRACE=1` prints stage times, `H3_SV2_SYNC=1` makes
  them GPU-synchronous, `H3_SV2_NO_NAX=1` keeps the BF16 linears on
  MPSGraph, `H3_SEEDVR2_MODEL_DIR` points the app at another model folder.
  `make h3_seedvr2_tests` compares every stage with a reference dump
  (`H3_SEEDVR2_FIXTURE`); `h3_seedvr2_cli` restores PNG frames.

## Regeneration on H3's own canvas (Open-H3 再生成)

The "Open-H3 再生成" method of 動画を拡大 is not a frame scaler: it is the
generation pipeline run again from the clip's own latents on a larger
canvas, NVIDIA's Open-H3-Regenerate-2K recipe without its LMS Sharp parts
(`docs/plans/UPSCALE_PLAN.md` appendix A.4 has the gating experiment and A.5 the
version and license facts). `OpenH3Regenerate.swift` drives it:

- **Steps.** The clip's `.h3lt` (written by every generation,
  `h3_params.save_latent_path`) is widened onto the target grid by LBH's
  3D-convolution latent upscaler (`h3_latent_upscale_file`, F32 MPSGraph
  conv3d, 19 s for 960×544 → 1344×768 × 37 latent frames), then
  `h3_generate` runs with `initial_latent_path` set to that file and
  `video_sigmas` set by the redraw strength: light (the default) is 0.4,
  0.2, 0, medium the recipe's two steps 0.7, 0.494118, 0, and strong the
  recipe's three steps 0.909375, 0.857143, 0.666667, 0 (which can come back
  as a different picture at every factor, `docs/plans/UPSCALE_PLAN.md` appendix A.8).
  The start state is `(1 − σ₀)·z_up + σ₀·ε` with the clip's seed, Euler
  steps follow (CFG 1), the audio latent is held clean and carried into
  the output, and the frames are decoded and written as usual. The LoRAs
  are the Open-H3 refiner (rank 384, strength 1) and LightX2V Turbo v1.2
  (strength 1; the loader applies its alpha/rank), stacked by the ordinary
  loader on the user's active checkpoint, in the user's compute mode (the
  FL2VA int8 cache or SSD streaming; always the FL2VA transformer, since the
  latent carries the picture and no reference goes in). The prompt is the
  clip's.
- **Sizes.** The DiT canvas is the released limit (`H3_MAX_PIXELS`,
  768×1344), so the output is the canvas itself: the chosen factor times
  the video's size, rounded to multiples of 32, brought down along the
  aspect until it fits (`OpenH3Plan`); 672×384 × 2 is 1344×768 exactly,
  960×544 is 1344×768 at every factor (a 0.8 % aspect change), 1024×576
  the same. The engine's internal-render-plus-host-upscale path is not
  used: it requires the render canvas to have exactly the output's aspect
  in multiples of 32, which for 1920×1088 only 960×544 satisfies. A video
  of a ×2 size (its latent at half the frames' size) is planned from the
  frames' size and its latent widened by the larger ratio. At the same size the
  latent skips the upscaler when its grid already matches.
- **Eligibility.** Project videos with their own latent at the clip's
  frame count: `H3LatentFileInfo` reads the `.h3lt` header
  (`h3_latent_file_info`) and the frame count must equal the record's. A
  joined video keeps only its last clip's latent, so it is regenerated
  through its clips; imported videos have none. Enlarged copies point at
  their original's latent as continuation does.
- **Weights (appendix A.5, step 3).** The setup sheet downloads the pinned
  revision's `lora/open_h3_regenerate_2k_lora.safetensors` (FP32, rank 576 =
  refiner 0–383 | Turbo 384–511 | Sharp 512–575, alpha = rank with the
  strengths folded into B), checks its SHA-256, and `h3_lora_extract_ranks`
  (`h3_lora_extract.c`) streams it tensor by tensor keeping lora_A rows and
  lora_B columns 0–383 as BF16 (4.15 GB, the merge's `__metadata__`
  extended with the source and range); the merged file is deleted after.
  The loader reads the result as an ordinary diffusers-layout adapter
  (`make test` runs `h3_lora_extract_tests` on a synthetic merge and
  checks `h3_lora_inspect` sees it). The latent upscaler's BF16 file (the
  same object as LBH's repository) and the repository's LICENSE, NOTICE,
  README and merge records are kept beside it; Turbo v1.2 is the LoRA
  folder's copy when its name and size match (its hash is checked when the
  record is written), else downloaded from its pinned revision. The record
  (`H3VSR_PROVENANCE.json`) holds every hash, the extracted range and the
  license statement; the sheet shows the MiniMax H3 Community License
  notice and links.
- **Cost (appendices A.4 and A.8, M5 24 GB).** 1344×768 × 56 frames in
  int8-cache mode: 318 s, peak 14–15 GB; the sheet estimates by frames ×
  pixels from that (in the app: 672×384 × 56 frames → 1344×768 in 4:19).
  Quality against SwiftVR at the same size is in
  A.4: the license-clean configuration (refiner + Turbo) redraws texture
  at generation quality but scores below SwiftVR on the no-reference
  metrics there, hence "experimental".
- **Switches.** `H3_OPENH3_MODEL_DIR` points the app at another model
  folder (`latent_upsampler/…`, `open_h3_refiner_r384_bf16.safetensors`,
  optional `turbo/…`).

## License

MIT — see [LICENSE](../LICENSE). Third-party notices (a Metal kernel design
adapted from ccv's FlashAttention implementation) are in
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). The inference engine
originates from [antirez/h3.c](https://github.com/antirez/h3.c) by
Salvatore Sanfilippo.

**Publishing generated videos.** MiniMax H3's license (its Acceptable Use
Policy, item 12) requires a clear disclosure that a video is AI-generated.
The app's “Export Video…” can put “AI-generated with MiniMax H3” in the
lower right (on by default); without it, use the platform's AI label or the
description. Every MP4 the app writes also records it in the file's
metadata.

**What a video records about itself.** Generated, joined and exported videos
carry an XMP packet (an MP4 `uuid` box) with IPTC's standard fields (Photo
Metadata 2025.1 / Video Metadata Hub 1.7): `Iptc4xmpExt:AIPromptInformation`
(the prompt, and each clip's directions for a joined video), `AISystemUsed`
(MiniMax H3), `AISystemVersionUsed` (FL2VA / Ref2VA) and `DigitalSourceType`
(trainedAlgorithmicMedia), plus `xmp:CreatorTool` and the settings to make it
again (the same as its `.json` record, absolute paths cut to file names) as
JSON in `h3capp:GenerationSettings`. Turning off “Record the prompt and
generation settings in the file” in Export Video… records only that it is
AI-generated and which model made it. Tools such as `exiftool -XMP:all
video.mp4` read it.
