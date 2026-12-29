# ComfyUI-H3cApp-Jobs

A ComfyUI node that has [H3cApp](https://github.com/JunzoKamahara/H3cApp) generate a MiniMax H3 video, with its sound, from text conditioning made in ComfyUI. H3cApp runs on the same Mac. It skips its own text encoder (Qwen3-VL-32B), and needs none installed.

A second node, **H3cApp Text Encode**, has H3cApp's own text encoder make that conditioning from a prompt (phase 1b). Two more split the generation at its latents, as ComfyUI's MiniMax H3 audio-video `LATENT` (phase 2): **H3cApp Latent from Conditioning** runs only H3cApp's DiT, and **H3cApp Decode Latent** runs only H3cApp's VAEs. **H3cApp Encode Video** encodes pictures and their sound into that latent with H3cApp's VAEs.

**Status:** phases 1a, 1b and 2 of issue #19. The video, text encode and pi-H3 paths are tested in ComfyUI 0.49.0 on a Mac Studio. So are the two latent nodes, including decoding ComfyUI's empty latent (`EmptyMiniMaxH3LatentAV`) and going back and forth with ComfyUI's video VAE (`VAEDecode`, `VAEEncode`). So is H3cApp Encode Video, with pictures, a resized picture and a video with its sound (its resampling of sound at other rates through torchaudio is not tested yet). Decoding with ComfyUI's audio VAE and ComfyUI's own MiniMax H3 samplers are not tested yet.

## What it needs

- H3cApp with external conditioning: `GET /api/capabilities` has `external_conditioning`. The local API must be on.
- The plain MiniMax-H3 video model active in H3cApp. No LoRA, or one pi-H3 adapter registered in H3cApp (`pi_h3_adapter`).
- In ComfyUI: MiniMax H3's text encoder (Qwen3-VL-32B), with **CLIP Text Encode** giving the positive conditioning. Do not change the layer (no CLIP Set Last Layer). H3cApp expects the hidden state after layer 50, before the final norm. The node cannot check this from the tensor.

## Install

Unzip into `ComfyUI/custom_nodes/`, so that you get `ComfyUI/custom_nodes/ComfyUI-H3cApp-Jobs/`, then restart ComfyUI. It needs no other packages.

`example_workflows/H3cApp_text_to_video.json` (drag into ComfyUI) wires **Load CLIP** (type `minimax`) → **CLIP Text Encode** → this node. `H3cApp_text_to_video_api.json` is the same graph in API format. `H3cApp_text_encode_to_video.json` (and `_api.json`) uses H3cApp's own text encoder instead: **H3cApp Text Encode** → this node, with no text encoder loaded in ComfyUI.

## The node: H3cApp Video from Conditioning (MiniMax H3)

| Input | Meaning |
|---|---|
| `conditioning` | One positive conditioning, text only. |
| `seconds` | 1 to 15 seconds. |
| `size_profile` | `square-medium` (512×512) and so on. `-x2` sizes are upscaled. Sizes larger than this Mac allows are refused by H3cApp. |
| `steps` | 2 to 40. |
| `seed` | Same seed and conditioning give the same video. |
| `server_url` | `http://127.0.0.1:8420` by default. |
| `api_token` | Leave empty: the node reads H3cApp's token on this Mac. |
| `timeout_seconds` | After this, the job is cancelled. |
| `copy_video` | `auto`: download the MP4 into ComfyUI's `output/H3cApp` when H3cApp runs on another machine (below). |
| `pi_h3_adapter` | Empty: plain MiniMax H3. Or the name of a pi-H3 adapter registered in H3cApp, run at its own strength; set `steps` to its own count (2 or 4). |
| `gguf_int8_stream` | Experimental (H3cApp v0.15.1 or later). `app setting` (default): as H3cApp's advanced settings say. `on`: H3cApp takes the int8 weights from its model's own file instead of reading its int8 cache file, so no cache file is needed: from a Q4_K/Q8_0 GGUF it makes them as each block is read (the same video, about 1-2% slower); a ComfyUI int8 (ConvRot) safetensors model's int8 values are used as stored (details differ with the same seed, about as fast as the cache, no pi-H3 adapter). Refused when the Mac does not use the int8 cache compute mode or the model's file is neither kind. `off`: the cache file. |

Outputs: `video_path`, the MP4 saved in the project open in H3cApp, and `job_id`.
ComfyUI does not show them on the node: connect `video_path` to ComfyUI's
"Preview as Text" (`PreviewAny`), as the example workflow does.

The progress bar follows H3cApp's own. With "control after generate", ComfyUI
changes the seed shown as soon as a run is queued: the seed a run used is the
one before, and H3cApp's job and video name show it.

What the node does:

1. Checks the conditioning. It takes one entry, batch 1, `[1, rows, 5120]`, with 1 to 2,048 rows. Every `minimax_token_tags` value must be 1 (text only). It takes no attention mask that hides rows, no area, time range or strength, no hooks and no references. Anything else is refused with the reason; nothing is dropped to make it fit.
2. Rounds the values to BF16 and writes them as the safetensors H3cApp takes.
3. Reads `GET /api/capabilities` and refuses early what H3cApp would refuse.
4. Sends one `POST /api/generate` (multipart/form-data) and checks the digest H3cApp reports for the rows.
5. Follows `GET /api/jobs/{id}` until the video is saved. Cancelling in ComfyUI cancels the H3cApp job.

Errors name the cause: H3cApp not running or its local API off (`unreachable`), a token H3cApp did not
accept (401; leave `api_token` empty on the same Mac), what H3cApp refused and why, or a job that failed
or was cancelled in H3cApp.

Not taken: negative conditioning or CFG (H3cApp's engine has none), pictures, videos or sounds to generate from, LoRAs other than one pi-H3 adapter, other models, and speed settings. H3cApp uses the defaults of its API for those.

For checks, setting `H3CAPP_SAVE_CONDITIONING` to a folder before starting ComfyUI keeps each file sent there, as `<sha256>.safetensors`. It is off by default.

H3cApp keeps the rows' digest, row count and source with the video, never the rows themselves. Its window and form are not changed.

## The node: H3cApp Text Encode (MiniMax H3)

Encodes a prompt with H3cApp's own text encoder (Qwen3-VL-32B, on the Mac
running H3cApp) and gives ComfyUI's `CONDITIONING`. No text encoder needs to
be loaded in ComfyUI. The rows are the ones a generation of that prompt reads,
so this node into **H3cApp Video from Conditioning** with the same settings
and seed gives the same video as the prompt typed in H3cApp. The conditioning
can also go to other nodes that take MiniMax H3's text conditioning.

| Input | Meaning |
|---|---|
| `text` | The prompt, up to 2,048 tokens. Spaces at either end are dropped, as H3cApp does. |
| `server_url`, `api_token` | As above. |
| `timeout_seconds` | After this, the job is cancelled. |

Output: `conditioning`, float32 `[1, rows, 5120]` with
`{"pooled_output": None, "minimax_token_tags": ones}`, the form ComfyUI's
MiniMax H3 text encoder gives. It needs torch, which ComfyUI has.

It needs H3cApp with `text_encode` in `GET /api/capabilities`, and the plain
MiniMax-H3 model with its text encoder installed. It sends
`POST /api/encode/text`, follows the job, takes the file from
`GET /api/jobs/{id}/result`, and checks the rows against the digest H3cApp
reports. The light text encoders are not offered: their rows are not
MiniMax H3's own.

## The nodes: H3cApp Latent from Conditioning and H3cApp Decode Latent (MiniMax H3)

These two split what the video node does at the latents, so ComfyUI's own
nodes can stand between H3cApp's DiT and its VAEs, or take the place of one.

**H3cApp Latent from Conditioning** takes the same inputs as the video node,
without `copy_video` and without the `-x2` sizes (those are enlarged after
decoding). H3cApp stops after its DiT (`"output": "latent"`); nothing is saved
in its project. Output: `latent`, ComfyUI's MiniMax H3 audio-video latent,
`{"samples": NestedTensor((video [1, 24, T, H/16, W/16], audio [1, 32, 2, A]))}`
in float32, normalized, the form **Empty MiniMax H3 AV Latent** and ComfyUI's
samplers with MiniMax H3 use. A pi-H3 adapter with its own pixel head is
refused: its pictures do not come from these latents.

**H3cApp Decode Latent** takes such a latent and has H3cApp decode it with its
own video and audio VAEs into an MP4 with sound, saved in the project open in
H3cApp (`POST /api/decode`). It gives `video_path` and `job_id`, and
`copy_video` works as on the video node. The video's record in H3cApp keeps
the latents' digest, length and size, and no prompt or settings. Taken: batch
1, no noise mask, 22 to 362 frames (17k + 5), even latent sizes within
768 x 1344; anything else is refused with the reason before it is sent.

The latents cross as a safetensors file (`video_latent` F32 `[24, T, H, W]`,
`audio_latent` F32 `[32, 2, A]`, and the metadata `format_version`,
`latent_space`, `model_family`, `frames`, `fps`, `width`, `height`), checked
both ways against the SHA-256 H3cApp reports. On the same Mac, H3cApp Latent
from Conditioning into H3cApp Decode Latent gives the same frames and sound as
the video node with the same settings and seed. The MP4 files are not
byte-identical: the hardware H.265 encoder does not repeat itself byte for
byte, even on the same frames.

`example_workflows/H3cApp_latent_split.json` (and `_api.json`) wires **H3cApp
Text Encode** → **H3cApp Latent from Conditioning** → **H3cApp Decode Latent**.

## Regenerating from a latent (MiniMax H3)

**H3cApp Video from Conditioning** and **H3cApp Latent from Conditioning** take
an optional `latent` input and a `denoise` (0.01 to 1, default 1). With a
latent, H3cApp starts from it instead of noise, as ComfyUI's KSampler does
with `denoise`: `steps` are the steps run, the last ones of a schedule of
steps / denoise steps (8 steps at 0.6 run the last 8 of 13). The size and
length are the latent's own, so `seconds` and `size_profile` are not sent.
The latent's sound is kept as it is; only its video is redrawn, and at
denoise 1 the video starts from noise. A latent whose sound is all zeros (as
**Empty MiniMax H3 AV Latent** gives) makes a silent video: zeros would decode
to a steady hum, so H3cApp keeps the latent of silence instead (an H3cApp
without this is refused before sending); leave `latent` unconnected to make the
video and sound from noise. A pi-H3 adapter is refused (it brings
its own time grid), and every step is evaluated whole. The latent is checked
against the SHA-256 H3cApp reports for what it took; H3cApp keeps only that
digest and the denoise, not the latent.

`example_workflows/H3cApp_regenerate_from_latent.json` (and `_api.json`) makes a
first take with **H3cApp Latent from Conditioning** (seed 1919), decodes it, and
redraws its video with **H3cApp Video from Conditioning** at denoise 0.6 (seed 7).

## The node: H3cApp Encode Video (MiniMax H3)

Encodes pictures, and their sound, with H3cApp's own video and audio VAEs
into ComfyUI's MiniMax H3 audio-video `LATENT`, as ComfyUI's VAE Encode does
with MiniMax H3's VAEs: for regenerating from it (above) or for ComfyUI's own
nodes. Nothing is saved in H3cApp's project.

- `images` (ComfyUI's `IMAGE`): frames taken at 24 fps, or one picture for a
  still of `still_seconds` (1 to 15, default 5). Of a longer run of frames the
  first 17k + 5 are used (22 to 362); fewer than 22 frames are refused. A video
  at another rate needs loading at 24 fps (the frames are not retimed).
- `size_profile`: the latent's size, without `-x2`; `auto` (default) takes
  the medium size of the pictures' shape. The pictures are scaled to fill it
  and centred, the overflow cropped, as H3cApp reads a file.
  ComfyUI's Load Image leaves a PNG's colour chunks (`cICP`, `gAMA`,
  `cHRM`) aside, while H3cApp applies them when it reads a file, so a PNG
  that carries them (a frame saved by ffmpeg marks BT.709) encodes
  differently through this node and as a file sent to H3cApp's API; a PNG
  without them gives the same latents byte for byte.
- `audio` (optional, ComfyUI's `AUDIO`): the sound under the frames,
  resampled to 32 kHz stereo (a rate other than 32 kHz needs torchaudio) and
  cut to the frames' length; a shorter sound is filled with silence. Without
  it, silence is encoded (never all-zero latents, which decode to a hum).
- The frames and sound go to H3cApp as one safetensors part
  (`POST /api/encode/video`); H3cApp's SHA-256 of what it received and of the
  latents it gives are both checked.
- The video encoder takes about 15 s for each 17 frames at 672×384 on an M5
  (24 GB).

`example_workflows/H3cApp_encode_picture_and_regenerate.json` (and `_api.json`)
encodes ComfyUI's `example.png` as a 2 s still, decodes it, and redraws it with
**H3cApp Video from Conditioning** at denoise 0.3 (seed 7) from a prompt.
MiniMax H3's schedule starts high: with 8 steps, denoise 0.3 starts the
video at σ 0.84 and 0.7 at σ 0.97, which redraws the picture almost from
noise (a prompt that does not describe it then makes another picture).
About 0.2 to 0.3 keeps the picture; higher values let it move more and
change more.

## H3cApp on another machine (Linux ComfyUI and the like)

The node needs nothing of macOS: ComfyUI on Linux (an NVIDIA GPU runs the
32B text encoder) can send to H3cApp on a Mac.

- Reach the Mac through an SSH tunnel (Remote Login on on the Mac), which
  keeps the traffic encrypted and `server_url` as it is:
  `ssh -L 8420:127.0.0.1:8420 <user>@<mac>.local`. Keep the local port
  8420 - H3cApp takes a generation only when the port in the address is its
  own (`403 host_not_allowed` otherwise), so no H3cApp of this machine may
  hold it. With the tunnel, `server_url` names this machine, so set
  `copy_video` to `yes`.
- Or turn on H3cApp's General Settings > "use the API from other devices on
  the same network" and set `server_url` to `http://<mac>.local:8420` or the
  Mac's address. That traffic is plain HTTP: a trusted network only.
- Give the token: `api_token`, or `H3CAPP_TOKEN` in ComfyUI's environment
  (it is in H3cApp's General Settings > API, and stays the same while access
  from other devices is on). The token file of an H3cApp on the ComfyUI
  machine is read only when `server_url` is that machine (`127.0.0.1`,
  `localhost`, `::1`), so a workflow naming another address never sends it
  there.
- `copy_video` (`auto` by default) downloads the MP4 when `server_url` is not
  this machine, into ComfyUI's `output/H3cApp` (never replacing a file), and
  the node then gives that path and shows the video. `yes` always downloads,
  `no` gives the path on the Mac. A run that gives no video takes the
  previous run's video away from under the node and shrinks the node back
  (`js/`, loaded by ComfyUI).

## License

MIT (see `LICENSE`).
