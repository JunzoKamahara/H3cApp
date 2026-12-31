---
name: h3capp
description: Generate videos and still images on this Mac with H3cApp (MiniMax H3) through its local HTTP API - start a job, follow it to the end, handle "busy", and find the output file. Use when the user asks to make, batch or script a video or picture with H3cApp, or to check what H3cApp is doing. Needs H3cApp running with its API turned on by the user.
---

# H3cApp local API

H3cApp is a macOS app that generates videos (with sound) and still images
with MiniMax H3, on the Mac itself. While it runs with its API on, it answers
plain JSON at `http://127.0.0.1:8420`. The full reference is `docs/API.md`
in the H3cApp repository (<https://github.com/JunzoKamahara/H3cApp/blob/main/docs/API.md>);
this skill covers the common path.

Use `scripts/h3capp.py` in this skill's folder (Python 3, standard library
only) for every call, for example `~/.claude/skills/h3capp/scripts/h3capp.py`,
`.claude/skills/h3capp/scripts/h3capp.py` in a project, or
`~/.agents/skills/h3capp/scripts/h3capp.py` for Codex: wherever this SKILL.md
is. It reads the token for you and never puts it on a command line.

## Rules

- **The API is off by default and only the user turns it on**: H3cApp >
  General Settings… (⌥⌘,) > API > Use the API (in Japanese: 全体設定… > API >
  APIを使う). Never turn it on yourself (no
  editing preferences, no UI scripting). Exit 4 means a missing token file,
  connection failure or timeout. Check the error and stop. A generation may
  still be running if the reply was lost.
- **The token stays out of sight.** The app writes a new token at each launch
  to `~/Library/Application Support/H3cApp/api-token` (mode 0600) and deletes
  it on quit (while other devices may use the API, it keeps the same token and
  file across launches). Read it each time (the script does); never print it, paste it
  into chat, put it in a command line or URL, or save a copy. Exit code 5
  (401) means the token changed (the app relaunched, or the user made a new
  one). A read or `wait JOB_ID` can simply be run again. For `generate`, look
  at what it printed: after `Accepted job …` the job goes on, so follow it
  with `wait JOB_ID` and never generate again; if it was refused before that,
  nothing started, so resend with the `client_request_id` it names.
- **Licenses are the user's to accept.** The video model is under the MiniMax
  H3 Community License; MiniMax H3 Image is under a different agreement (it
  excludes the EU, the UK, the Republic of Korea and the USA for the model and
  the images made); the light text encoders and upscalers have their own.
  Never send the `confirm_license` field. The script refuses it on every
  POST regardless of its value. Do not download, add or remove models for
  the user. Tell them what is missing and let them set it up in the app.
- **One job at a time, shared with the user's window.** Generating replaces
  the form in the window (prompt and settings) with your request, and the
  result goes into the project open in the window. Before a batch, say what
  you will run. Keep the `job_id` returned by your own generation. Never
  cancel a job based on an ID you found in `status` or `jobs`.
- **Other copies can run concurrently.** Before generating, check whether
  another H3cApp copy or GPU benchmark is running on the same Mac. If so,
  coordinate with its operator first. Neither an idle API nor low CPU use
  shows that the GPU is free.
- Paths in requests and replies are paths on the Mac running H3cApp. When it
  runs on another machine, send each local picture (PNG, JPEG or still WebP) with
  `upload FILE` first and give the printed `ref` (`upload:<id>`) where a path
  goes (`--first-frame`, `--last-frame`, `--reference`). An upload is kept for
  24 hours; `delete-upload ID` removes it sooner.

## Check first

```sh
S=<this skill's folder>/scripts/h3capp.py
python3 "$S" status          # engine_state, is_generating, project, job_id
python3 "$S" capabilities    # active model, ranges, which text encoders are ready
python3 "$S" project         # the open project's folder and its videos/images
```

`capabilities` tells you what the active model takes: `video_model.family`
(`hyperflow` needs 4, 6 or 8 steps and no LoRA), whether it has the standard
text encoder, and per text encoder `ready` and `can`. Use `validate` to check
a video request without generating (`valid`, `problems`, `memory.verdict`;
`warnings` holds advice that does not stop it, e.g. `pika_low_resolution`).
On `valid: false`, the script prints the report and exits 2. Correct the
problems before generating.

`status.form` and `validate`'s `normalized` show the window's whole form, so
they can still hold an old prompt, a `first_frame` / `firstFrame` or an
`imageInputMode` from earlier work: with `creation_method` `text` those are
not used, and your request replaces the prompt and settings anyway. A request
without frames or references makes a video from text; the record saved next
to the video (`<name>.json`, `draft`) shows what was used. Phase and stage
texts (`stage_title`, the progress lines) are in the app's language, often
Japanese (準備中 preparing, ノイズ除去 denoising, 映像への変換 decoding).

## Generate and wait

Write the prompt in English, following the prompt tips below, even when the
user asks in another language. Pass a short one with `--prompt "…"`; put a
long one in a temporary file (`P=$(mktemp)`), not in the user's project.

```sh
python3 "$S" generate --wait \
  --prompt-file "$P" --size landscape-medium --seconds 5 --steps 20
```

- `--wait` polls `GET /api/jobs/{id}` until the job is `completed`, `failed`,
  `cancelled` or `interrupted`, prints progress to stderr, then the job record
  as JSON on stdout. Exit 0 = completed, 1 = it ended otherwise (read
  `message`).
- **The output file** is the job's `result` (absolute path of the mp4 or
  png); every file the job made is in `outputs[].path`, inside
  `project_path`. Use those paths directly. Only when the app runs on another
  machine, `fetch-video OUT.mp4` downloads the current result.
- Without `--wait` it prints `{job_id, state}` at once; follow it later with
  `python3 "$S" wait JOB_ID` (add `--timeout SECONDS` to stop waiting; the job
  goes on in the app). `jobs` lists recent jobs, `job JOB_ID` shows one.
- `generate` takes `--client-request-id` first, then `client_request_id` from
  JSON, otherwise a new UUID. After a lost reply, check `jobs` first. If
  retrying, use the same ID and body so the app can return the recorded job
  (`"duplicate": true`). A new ID can start a second generation.
- `--gguf-int8-stream on` (experimental) has the app take the int8 weights
  from the model's own file instead of reading its int8 cache file, so no
  cache file is needed: made from a Q4_K/Q8_0 GGUF (the same video, about
  1-2% slower), or a ComfyUI int8 safetensors model's values as stored
  (details differ, about as fast as the cache, no LoRA or pi-H3); `off` reads the
  file; left out, the app's setting. Only in the `attentionCache` compute mode
  with all 50 layers and a transformer that can (`video.gguf_int8_stream` in
  `capabilities`); otherwise `400` with the reason (also for the GGUF kind
  with `codecopsd_correction`). A joined generation checks every clip before
  the first starts: a clip that would need a missing cache file is a `409`
  naming the clip. `generate-conditioning` takes it too.
- For more fields (references, first/last frames, LoRAs, joined clips, speed
  settings…) write the whole body as JSON and pass `--json body.json`; flags
  given as well override it. Field names and ranges are in `docs/API.md`. A
  value out of range is a `400` that names the range; nothing is clamped.

Sizes: `square-small`, `landscape-medium`, `portrait-large`… (add `-x2` for 2x
upscaled output), or `custom-<W>x<H>` (multiples of 32, 256–1344 a side, at
most 600,000 pixels, or 1,032,192 such as `custom-1344x768` on a Mac with
64 GB or more or a 24 GB+ M5 in `attentionCache` mode - `video.custom_size`
in `/api/capabilities`; `custom-256x256`
is the quickest test). Seconds 1–15 in
one generation, 16–90 by joined generation (needs an open project). Steps
2–40, default 20. Time grows with size, length and steps: on an M5 a
256x256, 2 s, 8-step video takes about 40 s; 5 s at 768x768 with 20 steps
takes minutes.

Still images: `--kind image --image-size 1024x1024 --prompt …`; an edit adds
`--reference /path/or/project-image.png` (repeatable; replaces any list in
`--json`), and the prompt names
them `<Picture 1>`, `<Picture 2>` in order. Needs an image model the user has
set up.

## When it answers 409 (busy)

`409` means it cannot start now: a generation, enlargement or RefMod is
running (from the window or another client), H3cApp Prompt Helper's local LLM
holds the GPU, or the request conflicts (a text encoder not set up, wrong
steps for a pi-H3 LoRA, something a Pika-H3-Flex LoRA does not support, a
reused `client_request_id` with another body). The script exits 3 and prints
the reason.

- If the reason is that something is running, wait and retry:
  `generate --wait-busy 600 …` retries for up to that many seconds while the
  409 says the app or the GPU is busy (another generation, a video or images
  being brought in or enlarged, Prompt Helper's LLM holding the GPU), and on a
  503. Any other 409 is not retried, even while something else runs. Once the
  deadline passes it exits 3 without starting another retry; if a retry was
  still in flight, check `jobs` and resend with the same `client_request_id`.
  Do not cancel the other job.
- Otherwise read the reason, fix the request or tell the user what to set up.
- From v0.15.2 the 409 carries a `code` when the video model is the cause:
  `model_not_selected` (no MiniMax-H3 model chosen) or `model_load_failed`
  (with the reason) need the user and are never retried; `model_loading`
  clears by itself and `--wait-busy` retries it, as it does `generation_running`
  and `busy`. For other nonempty codes, stop and read the error. Only
  uncoded replies use the text check. Older versions answered "a generation
  is already running" with no model ready. If that repeats while `status`
  shows no job and `engine_state` is not `ready`, tell the user instead of waiting.

For `generate-conditioning` (multipart), `503` with `engine_not_ready`
means the engine is unavailable. Check `engine_state` in `status` before retrying.

For JSON `generate`, `503` can mean H3cApp is preparing to install an update
and restart. `--wait-busy` retries until its deadline (exit 3). Once the app
has quit the script exits 4. Run the command again once `status` answers.
Each run reads the new token. A job running when the app quits ends `interrupted`.

## Prompt tips for MiniMax H3

- Write in English. Describe, in short concrete sentences: what is there, how
  it moves, the camera, and the sound. Example: `A small orange cat plays
  with a ball of yarn on a wooden floor, gentle movement. Static camera. Soft
  room ambience, no speech, no music.`
- The model makes sound too. Say what you hear; say "no speech" and "no
  music" when you want neither.
- Start with the style and the framing (`Live-action, cinematic, a
  medium-wide shot of…`). Give camera moves as type + amount + speed (`The
  camera pushes in with small amplitude at slow speed toward…`; types:
  static, push, pan, tilt, truck, pedestal, arc, tracking, zoom, shake, POV,
  roll).
- Spoken lines go word for word in the original language inside
  `<d>[English] …</d>` or `<d>[Japanese] …</d>`, with the speaker described
  before. Text shown on screen goes in double quotes, as written. Everything
  else stays in English.
- With the standard text encoder, Japanese prose is followed loosely; the
  light encoder `qwen3.5-9b` reads Japanese better, but write Japanese
  dialogue for it in kana (it misreads kanji).
- Introduce each person once by their looks and keep that wording. For the
  picture, write what happens rather than what does not; one clear action per
  few seconds.
- With first/last frames or references, describe the motion and the change,
  not what the picture already shows.
- MiniMax's own guide:
  <https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md>

## Other calls

`cancel JOB_ID` requires the ID from your own generation. The generic
`post /api/cancel` also requires a nonempty `job_id`. The API checks which
job is running but cannot verify who started it.

`upload FILE` sends a PNG, JPEG or still WebP to the app (`POST /api/uploads`) and
prints `upload_id`, `ref`, size and `expires_at`; it waits up to 180 seconds
for the app's answer (`--timeout SECONDS`), as the app may queue the
conversion for 30 seconds and convert for 60. `delete-upload ID` (or the
`ref`) deletes it. `generate-conditioning FILE.safetensors --size square-medium
--seconds 5 --wait` generates from text conditioning made elsewhere, such as
ComfyUI's MiniMax H3 text encoder, with no prompt (format and limits under
`external_conditioning` in `capabilities`; plain MiniMax-H3 only, no LoRA but
one pi-H3 adapter with `--pi-h3 NAME`, no negative conditioning); with
`--latent-out FILE.safetensors` it stops at the latents, waits and writes them
there (no video); with `--latent FILE.safetensors --denoise 0.3` it starts
from those latents instead of noise, as ComfyUI's KSampler does (their size
and length, so no `--size`, `--seconds` or `--pi-h3`; about 0.2 to 0.3 keeps
the picture's content, from about 0.6 it is redrawn almost from noise; the
sound is kept as it is, and all-zero sound latents give silence).
`encode-text --prompt TEXT --out rows.safetensors` (or `--prompt-file`)
runs H3's own text encoder alone (`POST /api/encode/text`, `text_encode` in
`capabilities`) and writes its rows, the file `generate-conditioning` sends.
`decode-latents FILE.safetensors --wait` decodes such
latents, or ComfyUI's MiniMax H3 latents in the same layout (`decode` in
`capabilities`), into an MP4 in the project. `encode-media FILE --out
FILE.safetensors` encodes a video with its sound (MP4, QuickTime) or an image
as a still (PNG, JPEG) into such latents with the app's own VAEs
(`--size`, `--seconds`, `--start`; `encode_video` in `capabilities`; about
15 s for each 17 frames at 672×384 on an M5); nothing goes into the project,
and the latents can be decoded or regenerated from. `fetch-result ID OUT` writes a
job's result (its MP4, rows or latents) to a file. `get PATH` and `post PATH --json FILE` reach other
endpoints in `docs/API.md`, such as `get /api/cache` (what the engine keeps
between generations, and under `keep_models_loaded` whether the app's
setting "Keep the video model loaded" is on: Macs with 64 GB or more,
changed in the app only, not over the API) and `post /api/cache/clear`
(frees it; 409 while a generation runs).
Exit codes are 0 for success, 1 for a failed, cancelled or interrupted job,
2 for invalid input, failed validation or another HTTP error, 3 for a
conflict (409) or wait limit, 4 for an unreachable API or transport timeout
and 5 for a refused token.
