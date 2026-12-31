# H3cApp local API reference

[English](API.md) | [日本語](API.ja.md)

This is a developer reference for scripting H3cApp locally. The app must be running. See the [README](../README.md) for installation.

## API

**The API is off until you turn it on** (from v0.10.0): in
**H3cApp > General Settings…** (⌥⌘,), API tab, turn on **Use the API**. It
starts listening at once, and the setting is kept for the next launch.
Turning it off closes the server and removes the token file; while it is
off no port is open and nothing is answered.

While `H3cApp.app` is running with the API on, it serves a plain JSON API on
`http://127.0.0.1:8420` — implemented over raw POSIX sockets (see
[HTTPServer.swift](../native/H3Spike/Sources/H3cApp/HTTPServer.swift)), not
Network.framework or any third-party server, and with no separate process
to start or stop. It drives the app's primary `GenerationViewModel`/engine
instance — the one the first window shows (see
[AppModels.swift](../native/H3Spike/Sources/H3cApp/AppModels.swift) and
[GenerationViewModel+API.swift](../native/H3Spike/Sources/H3cApp/GenerationViewModel+API.swift)).
It keeps answering with every window closed, as long as the app runs;
closing a window closes its project, so open one with
`POST /api/project/open` when needed. There is only ever one job at a time,
shared with the window showing that instance — pressing its generate button
and a `POST /api/generate` compete for the same slot, and whichever loses
gets a clear `409`.

POST requests from web pages on other origins get `403`: a request that
carries an `Origin` header other than `http://127.0.0.1:8420` or
`http://localhost:8420`, or `Sec-Fetch-Site: cross-site` / `same-site`, as a
browser adds, is refused, so a site you visit can't drive the app. Scripts
and `curl` send neither header and are unaffected; `GET` requests are
answered as before.

A request whose `Host` header names anything other than `localhost` or an
IP address (with any port) gets `403` (`host_not_allowed`), which keeps web
pages out through DNS rebinding: a page that points its own domain name at
127.0.0.1 still sends that name as `Host`. curl and scripting libraries set
`Host` from the URL, so `http://127.0.0.1:8420`, `http://[::1]:8420` or
`http://localhost:8420` just works. A name and port registered under
全体設定 > API, "Extra hosts that may use the API" - a Tailscale MagicDNS
name, a reverse proxy's name - is taken by every endpoint too: exactly that
name and port, no wildcards (a URL without a port, such as
`https://<name>/` through a TLS proxy, sends no port: register the name
with 443, or 80). The token is still needed, and the rule on `Origin`
above still holds. Uploads have a stricter rule (see "Uploading images").

Every request must carry the app's API token as
`Authorization: Bearer <token>`; without it, or with a wrong one, every
endpoint, `GET` ones included, answers `401`. `127.0.0.1` can be reached by
every account and every process on the Mac, not only yours, and the API
reads your prompts, paths and results and writes files as you, so the token
is what keeps it yours. The app makes a new token each time it starts and
writes it to `~/Library/Application Support/H3cApp/api-token`, a file only
your account can read (mode `0600`), and deletes the file when it quits
(from the menu, or on SIGTERM as `kill` sends; not when it crashes or is
force-quit) - except while other devices may use the API (below): then the
token and its file are kept across launches. Turning **Use the API** off
always deletes the file, and the next start makes a new token. Read the file
each time a script starts rather than keeping a copy of the token. **H3cApp > 全体設定…** (General Settings, ⌥⌘,) shows the
addresses and the token with buttons to copy them (and a curl example),
and **作り直す…** replaces the token at once. Do not put the token on a
command line or in a URL: other accounts on the Mac can read every process's command line with `ps`. With
curl, pass the header on standard input as in the examples below (`printf`
is built into the shell, so it never shows in `ps`); a script in another
language should read the file and set the header in its own code.

| Method | Path | Does |
|---|---|---|
| `POST` | `/api/generate` | Starts a job. JSON body fully replaces the current draft (see below); `202` once started, `400` on a bad request, `409` if a job is already running (also while H3cApp Prompt Helper's local LLM holds the GPU; see "Sharing the GPU" below). From v0.15.2, check the optional `code` on JSON `409` replies. For video (including `from_form`) and image requests, `generation_running` means a generation is in progress and `busy` covers other temporary work such as an import, cache build or enlargement. Video requests can also return `model_loading` (wait and retry), `model_not_selected` (add or select a model) or `model_load_failed` (check `error`). Earlier versions could report "a generation is already running" for an unavailable video model. Image model errors use their own messages and may omit `code`. The `202` reply carries `job_id` (follow it with `GET /api/jobs/{id}`) and `state`. With a `client_request_id` in the body (the client's own ID, 1 to 128 characters), sending the same ID with the same body again (key order does not matter) starts nothing and returns the same job with `200` and `"duplicate": true`, so a request whose reply was lost can be resent safely; the same ID with a different body gets `409`. While the app is still reading the header of a LoRA the body names (with `from_form`, of a LoRA that is on), the reply waits until it is read (so do `validate` and `draft`); if the project, the model or the form changes meanwhile, nothing starts and the reply is `409` (`valid: false` from `validate`). A `multipart/form-data` body takes instead text conditioning made elsewhere, and optionally latents to start from (see "Text conditioning made elsewhere (ComfyUI)" and "Regenerating from latents" below). |
| `GET` | `/api/status` | Engine/job state, progress fraction, phase/stage text, error message, and whether a result is ready. While several videos or a joined generation run, `batch` gives `index`/`total`/`chained` and the whole run's `elapsed_seconds` and `estimated_remaining_seconds` (the current video's live estimate plus the later ones, scaled by the pace seen so far); the top-level `estimated_remaining_seconds` stays the current video's. `generation_kind` is what the composer makes (`video` or `image`), `generating_image` whether the running generation makes images, and `form` the inputs the form holds: the video side's `prompt`, `creation_method`, `image_input_mode`, `first_frame`, `last_frame` and `references` (paths), and under `image` the image side's `prompt`, `size`, `width`, `height`, `count`, `references` (the pictures of an edit, as paths, in the prompt's order; empty for an image from the prompt alone) and `plan` (what the edit will take, once the form has worked it out - `null` until then and without references: `verdict` `ok` / `tight` / `too_large`, `text_tokens`, `vision_tokens`, `text_token_limit`, `dit_tokens`, `dit_reference_tokens`, `peak_bytes`, `memory_bytes`, `peak_stage`). `form_revision` is the form's revision (for `expected_form_revision` of `POST /api/draft`). `job_id` is the API job running now (`null` if none). |
| `POST` | `/api/cancel` | Cancels the running job, if any. With `{"job_id": "…"}`, cancels **that job only, and only while it runs** (an unknown ID gets `404`; a finished job, or another generation running, gets `409` and nothing is cancelled). |
| `GET` | `/api/jobs` | The record of the jobs `POST /api/generate` accepted (newest first, `limit`, default 50) and `active_job`. `?client_request_id=…` gives that ID's job (`404` if none). The last 200 are kept in `~/Library/Application Support/H3cApp/api-jobs.json` and survive a restart. |
| `GET` | `/api/jobs/{id}` | One job: `job_id`, `client_request_id`, `kind`, `state` (`accepted`, `running`, `completed`, `failed`, `cancelled`, `interrupted`), `message`, `project_path`, times (`created_at`, `started_at`, `finished_at`), `cancel_requested`, `outputs` (the files the job added to the project: `file`, `path`, `joined_clips`) and `result` (the one to show: a chain's joined video, else the last). While the job runs, `progress`: `fraction` (0 to 1, the window's progress bar), `stage`, `detail` (such as the step), `elapsed_seconds`, `remaining_seconds` (null until estimated). A job running when the app quits becomes `interrupted` (its `client_request_id` keeps returning it; generate again with a new ID). |
| `GET` | `/api/jobs/{id}/result` | The job's result file itself (`result` above: its MP4, or an image's PNG; for a `text_encode` job its rows, and for a job with `"output": "latent"` or an `encode_video` job its latents, as safetensors), for a client on another machine. `409` `job_not_completed` until the job has completed, `404` `no_result` when it made none, `410` `result_gone` once the file was moved, deleted or - a run without a project open - replaced by the next result, and for rows and latents (kept in memory: at most the newest eight of each, and 96 MiB of rows or 192 MiB of latents together) once newer ones pushed them out or H3cApp quit. Sent with `Content-Length` and `Content-Disposition` (the file's name). |
| `POST` | `/api/validate` | Checks a video body for `POST /api/generate` (with `count`) without generating. The body is read by the same code as `generate`, the form's own checks run (prompt, inputs, text encoder, continuation, custom clips, LoRA files, pi-H3 steps...), and then **the form and the LoRA settings are put back**: nothing changes, nothing starts. Always `200`, with `valid`, `problems`, `warnings` (what is worth knowing about a request that can still run: a list of `{"code", "message"}`, empty when there is nothing, without effect on `valid`; for now only `pika_low_resolution`, a Pika-H3-Flex LoRA below its published 480p sizes), `status` and `error` (and no `warnings`) when reading the body refused it, `normalized` (the form as read, in the shape a project saves), `memory` (`verdict`, `peak_bytes`, `memory_bytes` once estimated, else `"unchecked"`; with `codecopsd` also `counts: "upper_bound"`, `needs_mask` (too large uncompressed, decided once the references are read), `reference_share` and `limited_speedup`) and `form_revision`. Not yet for `"kind": "image"` or `from_form`. |
| `POST` | `/api/draft` | Puts the same video body into the form without starting a generation (to check it in the window and press Generate there). With `expected_form_revision` (`form_revision` of `GET /api/status`), a form changed since then gets `409` and nothing changes. A body refused while reading leaves the form and the LoRA settings as they were (`400`). `409` while generating. Accepted: `{"ok": true, "problems", "form", "form_revision"}` (`problems` are the form's warnings; they do not stop the draft). |
| `GET` | `/api/capabilities` | What this app and its models can be asked for: `api_version` (4), `jobs` (`client_request_id`, duplicate requests, cancel by job, the states), the app's version and build, the main endpoints, what `validate` and `draft` take, the ranges of seconds, custom-clip seconds, steps and count, the custom size limit on this Mac (`custom_size`: `max_pixels`, `side`), `gguf_int8_stream` (`setting`: the app's setting; `fl2va`, `ref2va`: whether the active model's transformer can; `fl2va_source`, `ref2va_source`: `gguf`, `comfy_int8` or `null`; `needs`; `experimental`), the active video model (name, `family`, steps, and **whether it actually has the standard text encoder, Qwen3-VL-32B**), the image model (P-H3-Image or not, light text encoders allowed or not), and per text encoder `ready`, `available` (for the standard one: the active model has it) and `can` (text, first/last frames, image references, RefMods, video/audio references, continuation, chained, custom clips, forced audio), and `codecopsd` (`available`, `profile_version`, `mask_algorithm`, `adapter`, what it needs and excludes, `image_edits`, and `correction`: the field `codecopsd_correction`, what it goes with and needs, its file's repository, size and SHA-256, `required: false` and `state` - `not_registered`, `checking`, `ready`, `missing` or `mismatch`). `pika_flex`: whether the active model takes Pika-H3-Flex, whether its FL2VA file is registered, its steps, inputs, what it excludes, `codecopsd` (`ref2va: true`, `fl2va: false`), and under `models` (`fl2va`, `ref2va`) whether each file is registered and its own inputs. `uploads`: whether images can be uploaded (`enabled`; `false` when uploads are turned off on this Mac or the build has no image decoder), the form field, `ref_prefix` (`upload:`), the content types taken, the limits and timeouts, how a picture is kept (`stored_content_type` `image/png`, `max_stored_bytes`, `normalization_profile` `png-rgba8-v1`, `max_concurrent_decodes`), and under `fields` where an `upload:` ref may go (see "Uploading images" below). This says what is set up; whether a request can run is `POST /api/validate`'s answer. |
| `POST` | `/api/uploads` | Receives one PNG, JPEG or WebP picture as `multipart/form-data` (one part, named `file`) and keeps its pixels, as a new PNG, for 24 hours, so that a request can name it as `upload:<upload_id>` - for clients on other devices, which cannot name a path on this Mac (see "Uploading images" below). `201` with `upload_id`, `ref`, `content_type`, `width`, `height`, `bytes` and `sha256` (of the file sent), `stored_content_type`, `stored_bytes` and `stored_sha256` (of the PNG kept), `normalization_profile`, `expires_at` and `expires_in`. |
| `DELETE` | `/api/uploads/{upload_id}` | Deletes an upload before it expires: `204`; `404` for one unknown, expired or already deleted, `409` while a job reads it, `400` for a path that is not an upload_id. Copies already made in a project stay. |
| `POST` | `/api/encode/text` | Runs H3's own text encoder on a prompt alone (JSON `{"prompt"}`), nothing else: `202` with a `job_id` (`kind` `text_encode`). Its rows, the file that `POST /api/generate` takes as text conditioning, are `GET /api/jobs/{id}/result` (see "Encoding a prompt alone" below). |
| `POST` | `/api/decode` | Decodes latents (`multipart/form-data`, the part `latent`: the app's, or ComfyUI's MiniMax H3 latents in the same layout) into an MP4 in the open project: `202` with a `job_id` (`kind` `decode`) (see "Latents: stopping at them, decoding them" below). |
| `POST` | `/api/encode/video` | Encodes a video with its sound, or a picture as a still, into latents with the app's own VAEs (`multipart/form-data`, the part `media` or `frames`); nothing goes into the project: `202` with a `job_id` (`kind` `encode_video`), and the latents are `GET /api/jobs/{id}/result` (see "Encoding pictures into latents" below). |
| `GET` | `/api/cache` | What the engine keeps between generations (the last encoding, the refined text, the AdaLN schedule, whether the prepared DiT and the video decoder are kept) and the setting “Keep the video model loaded” (`keep_models_loaded`; changed in the app only) (see "What the engine keeps between generations" below). |
| `POST` | `/api/cache/clear` | Frees what `GET /api/cache` shows, while nothing runs: `200` with `"cleared": true` and `freed_counted_bytes`; `409` `busy` during a generation, a batch or an int8 cache build. Models, LoRAs, uploads and int8 cache files are not touched. |
| `GET` | `/api/result/video` | Streams the current result as `video/mp4`; `404` if none, or once the next job's `generate()` call deletes it. |
| `GET` | `/api/result/image` | The project image in the preview, as `image/png`; `404` when none is shown. |
| `GET` | `/api/preview` | The progress preview of the running generation (General Settings > Generation > Progress Previews) as `image/png`: the latest picture. `404` until there is one, and while the preview is off. |
| `POST` | `/api/preview/settings` | `{"enabled": true \| false}` turns that preview on or off; turning it on downloads its small decoder (22.7 MB) when it is not here yet. Returns `enabled`, `decoder_ready`, `available`, `downloading` or `download_error` while it downloads or after it failed, and with a picture `step` and `steps`. `400` without a boolean `enabled`. The status (`GET /api/status`) carries the same as `denoise_preview`. |
| `GET` | `/api/models` | Registered H3 model directories (id, name, path, whether active). |
| `GET` | `/api/models/detail` | `?id=<model id>`: what a model holds, as Model Manager's details show it: `name`, `path`, `total_bytes`, `family` (`h3` or `hyperflow`), `steps` (the step counts it takes, or `{"min", "max"}`), and `sections` (`title`, `note`, `rows` with `title`, `status`, `lines`). `400` for an unknown id. |
| `POST` | `/api/models/add` | `{"path", "name"?}` registers a model folder (one holding `FL2VA`), as Model Manager's Add Folder… does. Returns `{"id"}`; `400` when the folder has no `FL2VA`. |
| `POST` | `/api/models/select` | `{"id"}` makes that model the active one. `400` for an unknown id, `409` while a generation runs. |
| `POST` | `/api/models/remove` | `{"id", "delete_files"?, "dry_run"?}` unregisters a model and deletes its generation caches; `"delete_files": true` also moves its files to the Trash where a request may (see [GGUF](GGUF.md#api)). Reports `targets`, `caches`, `freed_bytes`, `cache_bytes`, `shared_bytes`, `shared_files`, `refused` and `text_encoder_dependents` (with `dry_run`, only that), then `ok` and `failed`. `409` while a generation runs and for the active model. |
| `POST` | `/api/models/import` | Imports GGUF files (and a DiT in ComfyUI's int8 format) as a model: `files` or `folder`, `base_model` or `base_path`, `name`, `ref2va`, `without_text_encoder`, and `dry_run` for the import wizard's review only (nothing written). Returns `id`, `path`, `items` and `notes`. See [GGUF](GGUF.md#api). `409` while a generation runs. |
| `GET` | `/api/models/import/downloads` | `?kind=dit\|ref2va\|textEncoder\|vision\|shared` (and `repo`, a name or URL): what the import wizard would offer to download for that part - `repo`, `destination` and `choices` (`title`, `files`, `bytes`, `verified`, `unsupported`). It only lists. `403` when a web page on another site sends it; `502` when the listing fails. |
| `POST` | `/api/models/add_ref2va` | `{"id", "file"?, "dry_run"?}` adds Ref2VA to a model without it, as Model Manager's Add Ref2VA… does: for a model made from GGUF files `file` is the Ref2VA DiT GGUF and the rest is cloned from its FL2VA. An official model's Ref2VA is downloaded from Model Manager only (here, `dry_run` gives the plan: `downloads`, `download_bytes`, `clones`, `clone_bytes`). `409` when it already has Ref2VA. |
| `GET` | `/api/image-models` | Registered still-image model folders (id, name, path, whether active). An image model folder holds `transformer/` (the MiniMax H3 Image DiT), `vae/` (the image VAE and its `config.json`), `tokenizer/`; without a `text_encoder/` of its own (the same as a video model's), the `FL2VA/text_encoder` of a registered video model is read. `setup` describes the model the app downloads itself: `phase` (`idle`, `listing`, `downloading`, `copying the text encoder`, `verifying`, `done` or `failed: ...`), `location` (the folder the model's own folder is made in), `directory` (that folder), `installed`, `verified` (every weight's SHA-256 matched the pinned revision), `repo`, `revision`, `license`, `license_url`, `download_bytes`, while downloading `downloaded_bytes` / `total_bytes`, `text_encoder` (`own`: in the model's folder; `shared`: a video model's, read where it is; `needs_choice`: the chosen video model's was not found and those of the registered video models are not known to have the same contents (the same SHA-256 of each whole file), so none is read until it is chosen; `missing`: none to read), `text_encoder_directory` (the folder read, or `null`) and `text_encoder_video_model` (the folder of the video model chosen for it, recorded in the model's folder as `H3IMAGE_TEXT_ENCODER.json` with each file's size, the SHA-256 of its first MiB and the SHA-256 of the whole file; while it is not found, only another registered video model whose files are known to have the same whole-file SHA-256 is read; `null` when none was chosen). `phase` can also be `comparing the text encoder` (the check before a copy is given up) and `reading the text encoder` (a chosen video model's text encoder being read through for its SHA-256). |
| `POST` | `/api/image-models/add` | `{"path", "name"?}` registers an image model folder and makes it the active one; `400` with the reason when the folder is not one (a part is missing, or its transformer is a video model). Returns the list. |
| `POST` | `/api/image-models/setup` | `{"confirm_license": true}` starts the same chain as the setup sheet's button: downloads the MiniMax H3 Image DiT and VAE from Comfy-Org/MiniMax-H3-Image at its pinned revision (about 22 GB, resumable), fetches the VAE config, the tokenizer and the license text from MiniMaxAI/MiniMax-H3-Image, makes the text encoder of an installed video model available (a clone when the video model is on the same volume; on another volume no copy is made: the video model is recorded and its text encoder read where it is), checks every file's SHA-256 (a file that differs is deleted and named), writes the record beside the weights and registers the model. `400` without the confirmation - the MiniMax-H3-Image Community License Agreement applies, a different agreement from the video model's, which excludes the EU, the UK, the Republic of Korea and the USA for the model and for the images made; `409` while it is already running. A video model must be installed first. `"location"` (optional) is the folder the model's own folder is made in, on another disk for example - the sheet's Location; `null` goes back to the app's own. `400` with the reason when the model already has files at its present location (delete them in the sheet first), or when the folder is missing or cannot be written to. Returns the list; poll `GET /api/image-models` for `setup.phase`. |
| `POST` | `/api/image-models/setup/cancel` | Stops the setup (`409` if it is not running). A download resumes from where it stopped. |
| `POST` | `/api/image-models/share-text-encoder` | `{"video_model"?}` makes MiniMax H3 Image share a video model's text encoder (the setup sheet's 動画モデルと共用にする…): the copy in the model's folder and the text encoder of a registered video model holding the same files (names, sizes, first MiB) are read through in the background and their SHA-256 compared (`phase` is `comparing the text encoder`); when they match, the copy is deleted and the video model's is read where it is; when they do not, nothing changes and `phase` becomes `failed: ...`. `phase` is `idle` when done. `409` when the copy takes no space of its own (a clone) or no video model holds the same one. Also `409` while a `text_encoder.removing` left by an earlier switch is there and does not match that switch's record (the app deletes or restores only what the record accounts for). For a model already reading a video model's (or in `needs_choice`), `video_model` (a registered video model's folder) chooses which (`400` if it is not registered or has no text encoder); its files are read through in the background before it is recorded (`phase` is `reading the text encoder`; at once for files read before); one with different contents gives different images for the same seed. `409` during a setup or while an image is generated in any window. No image can be generated while the comparison or the reading runs. Returns the list. |
| `GET` | `/api/refmods` | The RefMod library (Model Manager > RefMod): each file's `id`, `name`, `path`, and from its header `format_version`, `bundle`, `file_name` and `members` (`index`, `kind` image/video/audio, `mode` full/compressed, `latent_t`/`latent_h`/`latent_w`, `tokens`, `name`, `source`, `pool`, `optimize_steps`, `supported`) - `null` while the file is still being read, with `error` when it cannot be. |
| `POST` | `/api/refmods/extract` | `{"path", "name"?, "mode"?, "resolution_cap"?, "latent_frames"?, "max_seconds"?}` makes a Full RefMod from an image, video or audio file into the RefMods folder: `mode` may only be `full` (`compressed` answers `400`: H3cApp no longer makes compressed RefMods, though it still loads them), `resolution_cap` the short-edge cap in pixels (default 1024), `latent_frames` the frames a video keeps (default 16), `max_seconds` the audio kept (default 15). `"paths": [...]` in place of `"path"` stacks 2 to 32 still images into one RefMod, one latent frame each in order (upstream's "stack"; `resolution_cap` defaults to 512 there; the first image sets the canvas and the others are cover-cropped to it). Answers `202` with `{"output"}`, the file it will write; `409` while another is being made. It runs on the engine's queue after any generation; `GET /api/status` reports `refmod_extracting` with `refmod_extract_phase`, `refmod_extract_progress` (the phase's own 0-1) and `refmod_extract_name`, and `message` says when it is done. |
| `POST` | `/api/refmods/extract/cancel` | Stops the RefMod being made (`409` if none is). |
| `GET` | `/api/loras` | Registered LoRA files (id, name, path, strength, recommended steps, whether enabled, step rule `sampler` and `audio_shift` as set in the model manager, and `recommended_sampling` from the file's metadata - `null` while the file is still being read). `pika_flex` tells a published Pika-H3-Flex file by its SHA-256: `null` for any other LoRA, `{"state": "checking"}` while the file is read, then `{"state": "identified", "model": "fl2va" or "ref2va", "precision", "supported", "steps"}`. |
| `GET` | `/api/upscalers` | The enlargement methods: `id`, `label`, `available`, `min_scale` and `max_scale` (the range `scale` takes; a given video may stop earlier), and `reason` when one can't be chosen (not on this Mac, or its model not installed); `busy_reason` while a generation, cache build or import keeps it waiting. For `swiftVR` also `model_directory`, `model_installed` (the original weights are here), `original_removed` (they were deleted after conversion), `cache` (the converted `.h3vc` it runs from, or null), `license_accepted`, `setup` (`idle`, `listing`, `downloading`, `verifying`, `converting n/30`, `failed: …`, `done`), and the pinned source: `revision` (the H-oliday/SwiftVR revision the download is fixed to, the last whose model card declared the weights under the Apache License 2.0), `declared_license`, `verified` (the files here were checked by SHA-256 against that revision) and `verified_at`. The download (about 20 GB) and the conversion are started in the app (動画を拡大 → モデルを準備…, or モデル管理 → 拡大モデル) or with `POST /api/upscalers/swiftVR/setup`. |
| `POST` | `/api/upscalers/swiftVR/setup` | `{"confirm_license": true}` starts the same chain as the sheet's button: lists the pinned revision, downloads what is missing, checks every file's SHA-256 against that revision (a file that differs is deleted and named in `setup`), saves the license text and the record beside the weights, and converts for this Mac. Returns `{"ok", "setup"}`; `400` without the confirmation (it stands for having read the license notice the app shows), `409` while it is already running or, before the first conversion, while a generation, cache build or import holds the GPU. Follow `setup` in `GET /api/upscalers`. |
| `POST` | `/api/upscalers/swiftVR/remove-original` | Deletes the downloaded original weights (about 20 GB) once they are converted. The converted cache stays and SwiftVR keeps working. Returns `{"ok", "freed_bytes", "cache"}`; 409 when the original weights are not here, not converted for this Mac yet, or the model is being set up. Converting again needs a new download. |
| `POST` | `/api/upscalers/seedVR2/setup` | `{"confirm_license": true}` lists the pinned revision of mlx-community/SeedVR2-3B-mlx-int8, downloads what is missing (about 4.7 GB, resumable), checks every file's SHA-256 against that revision (a file that differs is deleted and named in `setup`) and saves the Apache License 2.0 text and the record beside the weights. No conversion: the engine reads the files. Returns `{"ok", "setup"}`; `400` without the confirmation, `409` while it is already running. For `seedVR2` and `seedVR2Video`, `GET /api/upscalers` reports `model_directory`, `model_installed`, `license_accepted`, `setup`, `revision`, `declared_license`, `verified` and `verified_at`; `seedVR2Video` also `window_frames` (17), `overlap_frames` (5) and `blend` (`hann`), how it cuts the video. |
| `POST` | `/api/upscalers/openH3/setup` | `{"confirm_license": true}` lists the pinned revision of Efficient-Large-Model/Open-H3-Regenerate-2K, downloads what is missing (the merged FP32 LoRA, about 12.5 GB, the latent upscaler, 691 MB, the license files; resumable; plus LightX2V Turbo v1.2, 1.4 GB, when the LoRA folder has no copy of the recorded revision), checks every file's SHA-256 against that revision (a file that differs is deleted and named in `setup`), extracts the refiner part alone (ranks 0–383) from the merged LoRA as BF16 (`extracting`, about 4.2 GB), deletes the merged file and writes the record. Returns `{"ok", "setup"}`; `400` without the confirmation, `409` while it is already running. For `openH3`, `GET /api/upscalers` reports `model_directory`, `model_installed`, `license_accepted`, `setup` (including `extracting`), `revision`, `declared_license` (MiniMax H3 Community License), `verified`, `verified_at`, `turbo` (the Turbo file it uses) and `max_pixels`. In `GET /api/upscalers`, `openH3` also lists the strengths it takes as `strengths` (`id`, `label`, `sigmas`) and `default_strength`. |
| `GET` | `/api/text-encoders` | The text encoders a video can be made with: `standard` (H3's own Qwen3-VL-32B, in the model folder) and the light ones, `qwen3vl-4b`, `qwen3vl-4b-4layer`, `qwen3vl-2b`, `qwen3.5-9b`, `qwen3.5-9b-mlx4`. The light ones take no continuation, joined clips or given audio; they take first and last frames, image references and RefMods (not reference videos or audio), and image references for MiniMax H3 Image. Each entry has `id`, `label`, `ready`, `selected`, `takes_images` and `text_to_video_only` (its opposite); a light one also `download_bytes`, `missing_bytes` and `components` (`repo`, `revision`, `directory`, `present`, `verified`, `bytes`: the repositories it downloads, at pinned revisions). Top level: `selected`, `directory` (where they are kept), `setup` (`idle`, `listing`, `downloading`, `verifying`, `failed: …`, `done`), `setup_id`, `license_accepted` and `license_notice`. |
| `POST` | `/api/text-encoders/setup` | `{"id", "confirm_license": true}` starts what the sheet's button does for that light encoder: lists the pinned revisions, downloads what is missing (resumable), checks every file's SHA-256 against the app's records (a file that differs is deleted and named in `setup`) and writes a record beside them. Returns `{"ok", "setup"}`; `400` for another `id` or without the confirmation, `409` while one is already being set up. Follow `setup` in `GET /api/text-encoders`. |
| `GET` | `/api/project` | The open project: name, path, `untitled` (a window's untitled project, kept in Application Support/H3cApp/UntitledProjects until saved; one from version 0.9 or earlier stays in Untitled), count, and its videos (file, seed, completion time, generation time, `continued_from`, `can_continue`, and for a joined video `joined_clips` / `planned_clips`; `source_image` is the `asset_id` of the project image a video's first frame is; `model` is the model that made it, `name` and `id` as in `GET /api/models` (absent for videos made before this was recorded and for one brought in from a file; the video's record, the `.json` beside it, also has the model folder's name and, for an imported model, the files its parts came from); `weight_source` is where that job read the DiT's weights from (`resident`, `ssdBF16`, `attentionCache`, `ggufInt8` or `comfyInt8`; absent for videos made before this was recorded, ones decoded from latents and ones brought in from a file; a later version may add names), `mixed` for a joined video whose clips differ, with each clip's in the order joined in `clip_weight_sources` (an Open-H3 redraw has its own run's); `codecopsd`, for one made with it, has `dit_sequence` and `text_rows` before and after and per reference `index`, `dit_total`, `dit_kept`, and with Correct references `correction`: `strength` and `sha256`). Still images are under `images` (file, path, `asset_id`, `width`, `height`, completion time, `imported_from` for one brought in from a file, `has_latent`, and for a generated one `seed`, `prompt` and generation time; one made by an edit also has `references`, the pictures it was made from in order: `file`, `source_image` (the `asset_id` of the project image that picture is), the `width` and `height` it was encoded at and `used_latent`), with `importing_images` and `displayed_image` (the one in the preview). |
| `POST` | `/api/project/new` | `{"name", "directory"?}` creates a project from the current form (default directory `~/Movies/H3cApp`) and opens it. |
| `POST` | `/api/project/open` | `{"path"}` opens a project folder; the form takes its saved state. |
| `POST` | `/api/project/close` | Closes it. A window goes on with a new untitled project (`{"ok": true, "untitled": true}`); an untitled project with no video or image in it is deleted. |
| `POST` | `/api/project/save` | `{"name", "directory"?}` names the open untitled project: its folder, with every video, record and latent in it, moves to `directory/name` (default directory `~/Movies/H3cApp`) and the project takes the name. Waits for the move and returns the project; `400` for a project that already has a name or a folder that exists, `409` while a generation, enlargement, import, export or another move runs. |
| `POST` | `/api/project/move-video` | `{"video", "project"}` moves that video to the project folder `project`: its record and latent go with it, and for a joined generation its clips folder (`chains/<name>`); the input files the records use are copied into that project's `references`, and names already taken there get `-2`, `-3`… Waits for the move and returns `{"ok", "project", "video"}` (the name it has there); `400` with the reason (not a project, the same project), `409` while files are being written. |
| `POST` | `/api/project/restore` | `{"video"}` puts that video's request into the form with its seed fixed. |
| `POST` | `/api/project/use-as-reference` | `{"video"}` adds that video to the form as a reference video. |
| `POST` | `/api/project/delete-video` | `{"video"}` moves the video and its record to the Trash. |
| `POST` | `/api/project/join` | `{"video"}` joins the chain of continuations ending at that video into `<name>_joined.mp4` in the project, with a record, (cross-fading each carried-over stretch) and returns `{"path", "clips"}` when done. |
| `POST` | `/api/project/upscale-video` | `{"video", "upscaler"?, "scale"?, "strength"?}` makes an enlarged copy of that project video (`<name>_x2.mp4` at 2x, sound and metadata as they are); `scale` is a number with up to two decimals (default 2). It starts at 1 for the AI upscalers (the same size, redrawn) and at 1.1 for `standard` and `metalFX`, and stops at 8 for those two and at 4 for the others, and earlier for a video that reaches 4096 pixels a side, the GPU's memory or Open-H3's 1344x768: past that, a `400` naming the range. `upscaler` is `standard` (default: the same high-quality resize as the ×2 sizes), `metalFX` (MetalFX spatial scaling), `realESRGANGeneral` or `realESRGANAnime` (Real-ESRGAN AI upscaling, bundled), `swiftVR` (SwiftVR one-step AI video super-resolution; only when its weights are installed and converted, see docs/plans/UPSCALE_PLAN.md), or `swiftVRFourX` (the same model restoring at 4x, in overlapping tiles when the frame is large, and the frames shrunk to the chosen scale: gentler and truer to the source, about five times the time). `seedVR2` is SeedVR2-3B frame by frame (the most detailed and by far the slowest; only when its weights are installed; experimental); `seedVR2Video` is the same model on windows of 17 frames with 5 cross-faded frames shared between windows (less flicker, about twice the time, up to 1920×1088 on a 24 GB Mac; experimental). `openH3` is the Open-H3 regeneration: the video's latents widened and redrawn by H3 itself in two or three steps; `strength` picks how much is redrawn, `light` (default, σ 0.4), `medium` (σ 0.7) or `strong` (σ 0.909, the source's recipe), and answers `400` for any other upscaler; the size is rounded into H3's 1344×768 limit, only generated videos with their latent file qualify, only while `GET /api/upscalers` reports `model_installed`, and an invalid video, factor or `strength` returns `400` (experimental). Open-H3 returns `409` if H3 is unloaded or if the active model or compute settings prevent regeneration. For direct ComfyUI int8 the `code` is `unsupported_combination`. A required but missing int8 cache gives `attention_cache_missing`. Answers at once with `{"video"}`, the name it will have; `400` if a side would pass 4096 pixels, `409` while another is being enlarged, or for `swiftVR`, `seedVR2` and `seedVR2Video` while a generation, cache build or import runs (they need the GPU to themselves). `GET /api/status` (and `GET /api/project`) report `upscaling_video`, `upscale_progress` (0-1) and `message`. |
| `POST` | `/api/upscale-file` | `{"path", "output", "upscaler"?, "scale"?}` writes any video file enlarged to `output` (an `.mp4` path), with the same upscalers and scales. The video is written to a hidden file next to `output` and replaces it only when complete, so an existing `output` stays as it was if enlarging fails or is cancelled; `output` naming the input itself (also through `..`, a symbolic link or a hard link) is `400`. `403` when a web page on another site sends it (a foreign `Origin`, or `Sec-Fetch-Site: cross-site` / `same-site`); scripts and `curl` are unaffected. `409` as above. Answers at once; progress and the result as above. |
| `POST` | `/api/upscale/cancel` | Stops the enlargement running now; its unfinished file is removed. `409` if none is running. |
| `POST` | `/api/project/import-video` | `{"path", "size_profile"?, "carry_frames"?, "crop_position"?}` brings a video made elsewhere into the open project to continue it: converted to the size closest to its own (`"size_profile": "current"` keeps the form's, a size name uses that) and 24 fps, with the form set to continue it; `carry_frames` (22, 39 or 56; default 22) is how much of its end is carried over; `crop_position` (`[x, y]`, 0-1 each; default `[0.5, 0.5]`) is where the kept part sits across what a different aspect ratio cuts off (`[0, 0.5]` keeps the left). Answers at once with `{"video"}`, the name it will have; once converted it is listed by `GET /api/project` and usable as `continue_from`. |
| `POST` | `/api/kind` | `{"kind": "video" \| "image"}` switches what the composer makes. Each side keeps its own prompt and settings. |
| `POST` | `/api/project/import-image` | `{"path"}` or `{"paths": [...]}` brings image files into the open project as still images (`images/` in the project folder; an untitled project is started when none is open). A PNG is kept as it is; any other format is converted to PNG, upright, with the metadata it carried. Each gets a record naming the file it came from, and is not marked as AI-generated. Answers at once with `{"ok", "count"}`; the images are listed by `GET /api/project` once in (`importing_images` while it runs, `message` if a file could not be read). |
| `POST` | `/api/project/show-image` | `{"image"}` shows that image (a file name under `images` from `GET /api/project`) in the preview. |
| `POST` | `/api/window/show` | `{"panel"}` puts a sheet up over the window - `"advanced_settings"` (with `"section"`: the tab, `"basic"`, `"speed"` or `"lora"`), or `"model_manager"` (with `"section"`: `"models"`, `"images"`, `"loras"`, `"refmods"` or `"upscalers"`) - or `"text_encoder_setup"` (with `"section"`: a light text encoder of `GET /api/text-encoders`), or `"model_download"` (the model download wizard; with `"section"`: a light text encoder of `GET /api/text-encoders`, it opens without the standard text encoder and with that one chosen) - or takes the sheets down (`"none"`). For a script that photographs the window. |
| `POST` | `/api/project/use-image` | `{"image", "as"}` hands that image to the video form without generating: `"as": "first_frame"` starts a video from it (the image's prompt goes into an empty video prompt), `"last_frame"` ends on it, `"reference"` adds it as a reference image (the answer carries a `warning` when the active model has no Ref2VA). The composer switches to videos; the image is copied into the project's `references` like any other input, with its record. For an image edit instead: `"edit"` makes the image the image form's only reference, at the image's own size (an empty image prompt gets `Edit <Picture 1>. ` to start from), and `"edit_reference"` adds it to the image form's references; the composer switches to images. |
| `POST` | `/api/project/delete-image` | `{"image"}` moves the image, its record and its latent to the Trash. |
| `POST` | `/api/project/upscale-image` | `{"image", "method"?, "factor"?, "strength"?}` Enlarge: makes a larger copy of that image as a new project image. `method` is `redraw` (the default: the image model in use draws it again; it runs as an image generation, seen in `GET /api/status`'s `generating_image` and progress preview) or `standard`, `metalFX`, `realESRGANGeneral`, `realESRGANAnime`, `swiftVR`, `swiftVRFourX`, `seedVR2` (run as an enlargement, seen in `GET /api/project`'s `upscaling_video` and `upscale_progress`; `POST /api/upscale/cancel` stops it). `factor` is 1 to 8 (default 2; a redraw goes up to about 8 megapixels, the others to 4096 pixels a side); `strength` is a redraw's `gentle`, `standard` (default) or `strong`. `202` once started; `400` or `409` with the reason when it cannot start. The new image's record carries `upscaledFrom`, `upscaler` and `upscaleFactor` (and for a redraw `upscaleStrength`). |
| `POST` | `/api/project/move-image` | `{"image", "project"}` moves that image to the project folder `project` with its record and latent (a name already taken there gets `-2`, `-3`…). Waits for the move and returns `{"ok", "project", "image"}`; `400` with the reason, `409` while files are being written. |

`POST /api/generate` body fields, all optional except `prompt`:

| Field | Default | Notes |
|---|---|---|
| `prompt` | — | Required. |
| `size_profile` | `"square"` | A preset `<shape>-<size>` with shape `square`, `landscape` or `portrait` and size `small`, `medium` or `large`, plus `-x2` for the 2x upscaled output (e.g. `landscape-large-x2`: 960x544 upscaled to 1920x1088); or `custom-<W>x<H>` / `custom-<W>x<H>-x2` for a finished size of W x H (multiples of 32, or of 64 with `-x2`, which generates at half that size); the generated size must be at most 600,000 pixels with 256-1344 per side, or up to H3's released 768x1344 (1,032,192 pixels, e.g. `custom-1344x768`) on a Mac with 64 GB of memory or more, or on an M5 with 24 GB or more generating from the int8 cache (`compute_mode` `attentionCache`); `video.custom_size` in `/api/capabilities` gives this Mac's limit in the current compute mode. The older names `smallSquare`, `square`, `landscapeNative`, `landscapeUpscaled`, `portraitNative` and `portraitUpscaled` still work and stand for the matching small/medium presets (see `SizeProfile` in [GenerationModels.swift](../native/H3Spike/Sources/H3cApp/GenerationModels.swift)). |
| `seconds` | `5` | 1–15. |
| `steps` | `20`, or the first enabled Turbo LoRA's recommended steps; `6` with a HyperFlow H3 Flash model or a Pika-H3-Flex LoRA | 2–40; 4, 6 or 8 when the active model is HyperFlow H3 Flash ([GGUF](GGUF.md#hyperflow-h3-flash)), which also answers `400` with the reason for LoRAs, a speed preset other than `quality`, `reuse` other than 1, `dit_layers` other than 50, `sampler: "renoise"` and an `audio_shift` other than 3. |
| `reuse` | `2` | 1–3. The faster speed modes run at 1 whatever this is. |
| `compute_mode` | the app's own default for this GPU | `attentionCache`, `resident`, or `ssdStreaming`. |
| `gguf_int8_stream` | the app's setting (Use int8 without a cache file, under the int8 cache compute mode in the advanced settings; off unless turned on) | Experimental (from v0.15.1). `true` takes each DiT block's int8 weights from the active model's own file instead of reading the int8 cache file, so no cache file has to be built ([GGUF_INT8_STREAM.ja.md](perf/GGUF_INT8_STREAM.ja.md)). From a Q4_K/Q8_0 GGUF the GPU makes them as the block streams in - the same values, so the same video (about 0.4-1.9% slower on a 24 GB M5). A ComfyUI int8 (ConvRot) safetensors DiT's int8 values are used as stored, each linear's input rotated - quantized otherwise than the cache, so details differ with the same seed (on a 24 GB M5 about the time and memory of the cache); it takes no LoRA or pi-H3 adapter. The name is kept from when only GGUFs could. `false` reads the cache file. `400` with `true` unless `compute_mode` is `attentionCache`, the transformer the inputs use (FL2VA, or Ref2VA with references; in a chain, each transformer its clips run, never one no clip runs) is either kind, of plain MiniMax-H3, on a GPU with int8 tensor ops, `dit_layers` is 50, and for a ComfyUI int8 one no LoRA is on. The ComfyUI kind does not run Open-H3 regeneration either (which adds its Refiner and Turbo LoRAs), and the GGUF kind does not take Correct references (`codecopsd_correction`) yet. For Correct references the conflict is `400` when the body asks for the stream and `409` when the setting does. `/api/project/upscale-video` takes no stream flag, so Open-H3 with direct ComfyUI int8 returns `409`. In a chain, explicit `true` requires every transformer actually used to support streaming. An unsupported one returns `400`. If the flag is omitted and the app setting is on, only clips whose transformer cannot stream use a cache file. With `false` in int8 cache mode all clips use cache files. The app fixes each clip's source before starting. A required cache file missing or an adapter conflict caused by the setting gives `409` with the clip number and transformer before the first clip starts. Not recorded with the video's draft; the video's record keeps how it ran (`weight_source` in `GET /api/project`). `video.gguf_int8_stream` in `/api/capabilities` gives the setting, which transformer can and how (`fl2va_source`, `ref2va_source`: `gguf`, `comfy_int8` or `null`). |
| `speed_mode` | `"quality"` | `quality`, `fast`, or `fastest` (see [Speed modes](TECHNICAL.md#speed-modes)). |
| `dit_layers` | `50` | 35–50. Fewer blocks can break the audio. |
| `dit_layer_order` | `"hyperflow"` | Which blocks a layer count below 50 leaves out first: `hyperflow` or `h3tiny` (see [Speed modes](TECHNICAL.md#speed-modes)). Only `hyperflow` with a HyperFlow H3 Flash model. |
| `fast_attention` | `false` | `true` for [fast mode](TECHNICAL.md#fast-mode-experimental) (Fast (int8) under Attention in the advanced settings); `400` where it isn't available. |
| `sol_attention` | `false` | `true` for [Sol-Attn](TECHNICAL.md#sol-attn-experimental) (Sol-Attn (sparse) under Attention); not together with `fast_attention` (`400`); `400` where it isn't available. |
| `codecopsd` | `false` | `true` for Compress references (experimental): the app analyses the reference pictures and videos and leaves the parts with little motion or detail out of the DiT (and, with H3's own text encoder, out of what it reads). No extra weights. Needs a picture or video in `reference_paths`; `400` with RefMods, `continue_from`, a chained length, HyperFlow, Pika-H3-Flex's FL2VA adapter, `sol_attention`, `speed_mode: "fastest"` or `dit_layers` below 50. With Pika-H3-Flex's Ref2VA adapter it is kept apart from the switch for other models (`draft.codecopsdPika`), so a choice made for plain H3 never turns it on under Pika. Recorded with the video (`draft.codecopsd` or `draft.codecopsdPika`, and what was left out in `codecopsdRun`). |
| `codecopsd_correction` | `false` | `true` for Correct references (experimental): with Pika-H3-Flex's Ref2VA adapter and `"codecopsd": true`, the reference rows the compression keeps also go through CodecOPSD's reference-row LoRA (HikariDawn/CodecOPSD-H3-Ref2VA, strength 1, never merged into the model). It takes longer, and a person's appearance may change. Its file is optional and registered on its own (モデル管理 > 参照補正モデルを入手…, checked against its published SHA-256; not a LoRA of `GET /api/loras`). `400` without `"codecopsd": true`, without the Ref2VA adapter, or with `fast_attention`; `409` while the file is not registered, missing, being checked or not the published one - never generated without it. Recorded with the video (`draft.codecopsdCorrection`; `codecopsdRun.correctionStrength` and `correctionSHA256`, listed by `GET /api/project` as `codecopsd.correction`). |
| `sol_tau` | `0.5` | Sol-Attn's sparsity: `0.5` (Faster) or `1.0` (Fastest). |
| `text_encoder` | `"standard"` | `standard` (H3's own) or a light text encoder from `GET /api/text-encoders` (`qwen3vl-4b`, `qwen3vl-4b-4layer`, `qwen3vl-2b`, `qwen3.5-9b`, `qwen3.5-9b-mlx4`), once it is set up and for what it takes (`takes_images`) - otherwise `409` with the reason. Recorded with the video. |
| `seed` | random | 0–18446744073709551615, as a number or a decimal string (a string keeps a large seed exact for clients whose JSON numbers are doubles). |
| `first_frame_path` / `last_frame_path` | none | FL2VA anchors; cannot combine with `reference_paths`. Either may be `upload:<upload_id>`, an image sent with `POST /api/uploads`. |
| `frame_latents` | `false` | `true` conditions the clip by the latent a first/last frame image was generated as, instead of encoding the image again - only for an image generated here (or its copy in the project's `references`) whose size is exactly the clip's generated canvas; any other frame is encoded as usual. It skips the VAE encode (about 6 s at 768x768) and does not make the first frame closer to the image; experimental. |
| `seconds` / `chained` / `chain_clip_seconds` | `5` / `false` / `7` | 1-15 s are made in one generation; 16-90 s (or 15 with `"chained": true`) by joined generation, from clips of 5 or 7 s, into one joined video. A joined length needs an open project and `count` 1. |
| `clip_prompts` | none | Joined generation only: an array of strings, one per clip in order, each added after `prompt` for that clip (an empty string or a missing entry uses `prompt` alone). |
| `clip_references` | none | Joined generation with reference images only: an array of true/false, one per clip in order, whether that clip uses the reference images (missing entries do). |
| `clips` | none | Custom Clips: an array of objects, one per clip: `seconds` (3-15; default 7), `prompt` (added after `prompt`), and from the second clip `images` (`same` / `references` / `frames`), `reference_paths`, `first_frame_path` (the clip then starts from it, joined with a cut), `last_frame_path`, `audio` (`carry_on` / `file` / `none`), `audio_path`, `audio_offset`. The first clip uses the request's own images and lip sync. Needs an open project. A clip's `first_frame_path`, `last_frame_path` and `reference_paths` take `upload:<upload_id>` too; `audio_path` does not. |
| `continue_from` | none | A video of the open project (a file name from `GET /api/project`) to continue: its last 22 frames and their sound are carried over. Needs the same size; not with first/last frames (references are fine). An enlarged copy is continued at its original's size, and the new clip is then enlarged the same way into a copy that continues it (`upscaling_video` in `GET /api/status` while that runs); not with a chained length. |
| `forced_audio_path` / `forced_audio_offset` | none / `0` | Lip sync: this file's audio (an audio file or a video's soundtrack), from `forced_audio_offset` seconds on, is held as the soundtrack while the picture is generated to match it, and the output carries that audio itself. Works with every creation method. |
| `reference_paths` | `[]` | Ordered Ref2VA references; image/video/audio is auto-detected per path, and a `.safetensors` path is a RefMod (a saved reference latent, see `GET /api/refmods`). An entry may also be an object `{"path", "strength"?, "member"?}` for a RefMod: `strength` above 0 and at most 1 (default 1), `member` the 0-based member of a bundle (required for a bundle; `-1`, the default, for a single-latent file). A video as `{"path", "sound": true}` brings its own sound as a reference too (off by default; `409` with the reason for a video without sound, or when the reference or the output is under about 2.4 seconds). The prompt calls the videos with `sound` and the audio files `<Audio 1>`, `<Audio 2>` and so on, in their order. At least one image, video or RefMod is required if any audio path is included. An image may be named as `upload:<upload_id>` (an entry's string or an object's `path`). |
| `loras` | `[]` | The LoRA stack for this job: names from `GET /api/loras`, or `{"name": ..., "strength": 0.8}` objects (strength multiplies the adapter's trained scale; omitted keeps the entry's saved strength). An object may also set `"sampler"` (`"auto"`, `"euler"`, `"renoise"`) and `"audio_shift"` (0 = auto); like strength, these are saved to the entry. Omitting `loras` means no LoRA, even if some are switched on in the window. With a pi-H3 adapter in the stack (Lakonik/pi-H3: `pi_h3_*_dwd_adapter_int8_convrot.safetensors`, or `pi_h3_*_adapter/diffusion_pytorch_model.safetensors`, listed by its folder's name), `steps` must be the adapter's own count, 2 or 4 (its entry's recommended steps, which the file name gives) - anything else is answered `409` with the reason before the generation starts - and `speed_mode` and `reuse` are not used: every step is computed in full, and the video's record says `quality` and reuse 1. **Pika-H3-Flex** (a file `GET /api/loras` reports under `pika_flex`) is chosen by its name here and sets its own 6 steps, schedule and strength 1; its schedule cannot be asked for without it. There is one file per use: the `fl2va` one works from text, a first image, or first and last images; the `ref2va` one works from `reference_paths`: up to 9 pictures and up to 3 videos (2 to 15 seconds each, 15 in all), at least one of either, and beside them up to 3 sounds: audio files (2 to 15 seconds each, 15 in all) and videos with `"sound": true` together, 15 seconds of sound used and 12 references in all. The prompt calls them `<Picture 1>`, `<Picture 2>`, `<Video 1>`, `<Audio 1>` and so on, each kind in its own order. Of a video or a sound, only the beginning is used, up to the length being made. With the wrong one, or the `ref2va` one without references, nothing starts and the reason names the one to use. Another LoRA beside it, a strength other than 1, `steps` other than 6, `speed_mode` other than `quality`, `reuse` other than 1, `dit_layers` other than 50, a `sampler` other than `auto` and an `audio_shift` other than 0 or 3 get `400` with the reason; the other use's file, RefMod references, more than 9 pictures, 3 videos or 3 sounds, a video or a sound outside those lengths, a joined length, a continuation and `forced_audio_path` get `409`, as does a file still being identified (retry). A LoRA that also corrects AdaLN on the dense time embedding (issue #13's 8-step Turbo v1.2) runs on a pruned transformer only when the app was started with `H3_TIME_EMBEDDER` (that model's full checkpoint or its `time_embedder`, see `tools/extract_time_embedder.py`); otherwise `409` before anything runs, naming the transformer. |
| `sampler` / `audio_shift` | from the LoRAs | Override the [step rule and audio shift](TECHNICAL.md#step-rule-and-audio-shift) for this one job only (`"auto"`, `"euler"`, `"renoise"`; 0 = auto), e.g. for A/B tests. |
| `lora_name` / `lora_scale` | none | Older single-LoRA form of `loras`; ignored when `loras` is given. |
| `count` | `1` | 1–20 videos in a row with different seeds; above 1 needs an open project. |
| `from_form` | `false` | `true` generates from the form as it is (e.g. after `/api/project/restore`); only `count` (and `kind`) may accompany it. |
| `kind` | `"video"` | What to make. `"image"` makes still images with the active image model and takes its own, smaller body: `prompt` (required), `image_size` (`<width>x<height>`, each side a multiple of 32 from 256 to 4096 - the same sizes as Custom… in the app - or a preset name such as `square-standard`, `landscape-large`, `portrait-standard` or `square-xl`; default the form's), `seed` and `count` (1–20; the first image uses `seed`, the rest draw their own). `references` makes it an edit: an array of up to 16 pictures - image files by full path, images of the open project by the file name `GET /api/project` lists, or images sent with `POST /api/uploads` as `upload:<upload_id>` - which the prompt calls `<Picture 1>`, `<Picture 2>`, … in that order (for example `Edit <Picture 1>. Replace the cup with the bird from <Picture 2>. Keep everything else.`); outside files and uploads are copied into the project's `references` first. A picture's longer side may be at most 12.25 times its shorter one, and the text encoder takes 16384 tokens in all - about 1024 a square picture, so fifteen of them; an edit that cannot fit (that, or this Mac's memory) is refused with the reason when it starts. Without `references` the image is made from the prompt alone, whatever the form held. `reference_short_edge` (512–2048; default 1024) is the longest short side a reference is encoded at for the image model - a smaller picture is enlarged to 1024, and 2048 keeps a large picture's detail at several times the time. `reference_latents` (`true`/`false`; default `true`) takes the latent of a reference that is an image generated here - used at its own size, its file unchanged since - instead of encoding the picture; `false` encodes every reference. `text_encoder` (default `standard`, the Qwen3-VL-32B shared from a video model) picks a light text encoder of `GET /api/text-encoders` for MiniMax H3 Image (not P-H3-Image); with `references` only `qwen3.5-9b` and `qwen3.5-9b-mlx4`, which read pictures. It is kept as the form's (`GET /api/status`, `form.image.text_encoder`) and in each image's record. `codecopsd` (`true`/`false`; default `false`) compresses the references of an edit (Compress references, experimental): the parts of each picture with little detail are left out of the DiT, and with the standard text encoder also out of what it reads; MiniMax H3 Image only (`400` for P-H3-Image or without `references`); recorded in the image's record (`draft.codecopsd`, `codecopsdRun`) and listed by `GET /api/project` as `codecopsd`. The images go into the open project (an untitled one is started when none is open) with a record and a latent each, and are listed by `GET /api/project`; `409` with the reason when no image model is registered. A request without `kind` makes a video and switches the composer to videos. |

A value outside its range, or of the wrong type (`true`, `"5"` or `2.5`
where an integer is expected), is a `400` naming the allowed range; nothing
is clamped or rounded silently.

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

Standard input then carries the header, so a body kept in a file is sent
with `-d @file`:

```sh
TOKEN_FILE="$HOME/Library/Application Support/H3cApp/api-token"
printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -X POST http://127.0.0.1:8420/api/generate -H @- -H "Content-Type: application/json" -d @request.json
```

### From other devices

The API listens on `127.0.0.1` only unless **全体設定 >
同じネットワークのほかの機器からAPIを使えるようにする** is on. Then it also
answers on the Mac's network addresses - the settings list them, such as
`http://192.168.1.5:8420` and `http://<name>.local:8420` - so another Mac or
a phone on the same network can use it, with the same token. While this is
on the token is kept across launches (another device cannot read the token
file); turning it off replaces it, so a token handed to another device stops
working. macOS may ask once whether H3cApp may accept incoming connections.

The traffic is plain HTTP, not encrypted: any device on the same network
can read the token, prompts and videos as they pass. Use it only on a
network you trust, such as your home's; elsewhere, reach the Mac through an
SSH tunnel instead (`ssh -L 8420:127.0.0.1:8420 <user>@<mac>.local`, with
Remote Login on), which keeps the API on `127.0.0.1`. Paths in requests are
paths on the Mac running H3cApp; send pictures with `POST /api/uploads`
(below) and name them as `upload:<upload_id>`, and fetch what a job made with
`GET /api/jobs/{id}/result`. A connection has 10 seconds
to send its request line and headers, and 32 connections are served at once.
An ordinary (JSON) body may pause for at most 30 seconds, take at most 120 in
all, and is at most 1 MiB (`413`). The multipart bodies have limits of their
own (their sizes are in the sections below): a picture to upload, text
conditioning and latents (`POST /api/uploads`, a multipart `POST
/api/generate`, `POST /api/decode`) may pause for 20 seconds and take 120 in
all; what `POST /api/encode/video` encodes may pause for 30 seconds and take
900 (15 minutes), one body at a time.

### Uploading images

A client on another device cannot name a file on the Mac, so it first sends
each picture with `POST /api/uploads` and then names it as
`upload:<upload_id>` (the reply's `ref`) where a request takes an image:

- `"kind": "image"`: `references`.
- Videos (`POST /api/generate`, `/api/validate`, `/api/draft`):
  `first_frame_path`, `last_frame_path`, `reference_paths` (an entry's string
  or an object's `path`), and the same fields of each `clips` entry.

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

What is taken:

- One picture per request: a `multipart/form-data` body with one part,
  named `file` (a file name is optional). Nothing may follow the closing
  boundary, and a part with `Content-Transfer-Encoding` is refused (`400`).
  `Content-Length` is required (`411`); `Transfer-Encoding: chunked` is not
  taken (`501`).
- PNG, JPEG or WebP (lossy, lossless, with or without alpha), one still
  picture. The file's bytes decide; a part's `Content-Type` other than
  `application/octet-stream` must agree. Otherwise `415` with `code`
  `unsupported_type`, `type_mismatch`, `animated_image` (an animated PNG or
  WebP) or `unreadable_image` - also a file cut short or whose structure
  does not hold together: a PNG must reach IEND with every chunk's CRC
  right, a JPEG must end its image data, a WebP's RIFF size must be reached
  and filled exactly by its chunks, in a layout the format has, with its
  canvas the image's size. (Image data damaged inside chunks whose sizes
  agree is not caught: it is drawn as far as it goes, as the app would draw
  the same file.)
- At most 32 MiB a picture (`413` `upload_too_large`; the body may be 64 KiB
  more) and 33,554,432 pixels (`413` `too_many_pixels`); headers at most
  16 KiB (`431`).
- Two uploads are received at once (`429` `upload_busy`), 1 GiB is kept in
  all (`507` `upload_quota`; while an upload is converted it holds 160 MiB of
  that), and there must be room on the disk (`507` `disk_full`).
- The `Host` header must name this Mac with the API's port: `127.0.0.1`,
  `localhost` or `[::1]`, and with access from other devices on, its
  `<name>.local` and its addresses; or a name and port registered under
  全体設定 > API, "Extra hosts that may use the API". Otherwise
  `403` `host_not_allowed`; a missing or malformed `Host` gets `400`
  `bad_host`. This stricter rule holds for `POST /api/uploads` and
  `DELETE /api/uploads/…`.
- The body may pause for at most 20 seconds and take at most 120 in all
  (`408` `upload_timeout`). An upload cut short keeps nothing.
- The token is checked from the headers before the body is read, so a wrong
  one gets `401` at once. With `Expect: 100-continue`, `100 Continue` is sent
  only once the headers are accepted (another `Expect` gets `417`). While the
  app is getting ready to update and restart, or the API is turning off, the
  answer is `503` (`unavailable`).

How a picture is kept:

- The file sent is opened only by H3cApp's image decoder, a separate process
  in the App Sandbox with no other rights, one picture at a time (waiting
  over 30 seconds: `429` `decode_busy`; decoding over 60 seconds: `503`
  `decode_timeout`; the decoder failing or missing: `503`
  `decoder_unavailable`). It decodes as the app reads an image itself: full
  size, EXIF orientation applied once, sRGB.
- The app keeps those pixels as a new PNG (RGBA, 8 bits, sRGB; alpha kept,
  255 for a picture without one) with nothing else of the file sent: no EXIF,
  colour profile, thumbnail or text. A generation reads the same model input
  from it, bit for bit, as from the file sent. At most 160 MiB
  (`413` `normalized_too_large`). The file sent is not kept.
- `defaults write dev.kamahara.h3c-app H3cApp.apiUploadsDisabled -bool YES`
  stops new uploads on this Mac (`503` `uploads_unavailable`; uploads already
  kept stay usable); a build without the image decoder (`swift run`) takes
  none either. `H3cApp.apiUploadsWebPDisabled` stops WebP alone (`415`
  `unsupported_type`; `allowed_content_types` leaves it out).

How long it is kept and how it is used:

- An upload is kept for 24 hours from its arrival (`expires_at`; using it
  does not extend it), then deleted; also when the caches folder is cleared.
  Sending the same file again makes a new upload. `DELETE
  /api/uploads/{upload_id}` deletes one sooner.
- Uploads are kept in `~/Library/Caches/<bundle id>/APIUploads-v2`, which
  only your account can read. Uploads of earlier test builds (`APIUploads`)
  are not used (`404`). A request may not name either folder, by any path
  that leads there (`400` `upload_path_not_allowed`; a path that cannot be
  checked: `400` `path_not_checkable`), and answers do not show it:
  `GET /api/status`, `validate`'s `normalized` and `draft`'s `form` name an
  upload as `upload:<upload_id>`. A failure inside the folder is `500`
  `upload_storage_failed`, without its path.
- When the result goes into a project - always for images (an untitled
  project is started when none is open), for videos when one is open - the
  uploads are copied into the project's `references` folder before anything
  starts, and the job, the form and the project's records name the copies:
  the project keeps working after an upload expires or is deleted.
- A video made without a project reads the upload itself, which is then
  kept (not deleted, not expired) until the job ends; `DELETE` gets `409`
  meanwhile.
- `POST /api/draft` into an open project copies the uploads there too.
  Without a project the form names the upload, so it can be used until the
  upload expires; generating from the form after that gets `404`. Once it has
  expired or been deleted the form still shows it as `upload:<upload_id>`.
  A generation started from the window with that form also keeps the form's
  uploads while it runs (`DELETE` gets `409`). Only the inputs that
  generation reads count (the images of the creation method in use, an
  image's references): an upload the form keeps from another method does
  not stop it once it has gone.
- `POST /api/validate` copies nothing; an upload it cannot use is answered
  with `200`, `"valid": false` and the `status` and `code` a generation would
  get.
- An unknown, expired or deleted upload gets `404` `upload_not_found`;
  `upload:` followed by anything but an upload_id gets `400`
  `malformed_upload_ref`, and an upload in a field for sound
  (`forced_audio_path`, a clip's `audio_path`) `400` `upload_not_allowed`.
  `upload:` anywhere else, such as in a prompt, is plain text.
- A request with a `client_request_id` is compared as it was sent, with its
  `upload:` refs, so a retry gets its job (`200`, `"duplicate": true`) even
  after the uploads are gone.

### Text conditioning made elsewhere (ComfyUI)

A client that encodes the text itself, such as ComfyUI with MiniMax H3's
text encoder, can send the rows to `POST /api/generate` as
`multipart/form-data`, with no prompt. H3cApp then skips its own text encoder
(it need not be installed). `GET /api/capabilities` describes what is taken
under `external_conditioning`; a client that does not find it sends nothing.
The ComfyUI node in `tools/comfyui/ComfyUI-H3cApp-Jobs` does all of this.

```sh
TOKEN_FILE="$HOME/Library/Application Support/H3cApp/api-token"

printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -X POST http://127.0.0.1:8420/api/generate -H @- \
    -F 'params={"seconds": 5, "size_profile": "square-medium", "seed": 7};type=application/json' \
    -F 'positive_conditioning=@rows.safetensors;type=application/octet-stream'
# 202 {"job_id": "…", "state": "running", "external_conditioning": {"sha256": "…", "rows": 35,
#      "source_profile": "qwen3-vl-32b-l50-pre-final-norm", …}, …}
```

- Two parts, each once, in either order: `params` (`application/json`, a JSON
  object, at most 1 MiB) and `positive_conditioning`
  (`application/octet-stream` or `application/x-safetensors`), and
  optionally a third, `latent` (see [Regenerating from latents](#regenerating-from-latents)). An unknown,
  repeated, missing or empty part gets `400`, a part too large `413`, another
  type `415`. `Content-Length` is required; the body is at most
  `max_body_bytes` (63,986,448 bytes, about 64 MB: the largest rows, the
  largest latents and 1 MiB of params, with room for the framing), two such
  bodies are taken at once (`429` `intake_busy`), and nothing is written to
  disk.
- The safetensors: `embedding` BF16 `[rows, 5120]` (1 to 2,048 rows, finite
  values), optional `tags` U8 `[rows]` all 1 (text only), and `__metadata__`
  with `format_version` `1`, `target_space`
  `minimax-h3-text-5120-pre-refiner`, `source_profile`
  `qwen3-vl-32b-l50-pre-final-norm` (Qwen3-VL-32B after layer 50, before the
  final norm: H3's own text rows) and `modality` `text`. Nothing else is
  taken (`400` `invalid_conditioning`).
- `params` takes `seconds` (1 to 15, default 5), `size_profile` (default
  `square`, 512×512), `steps` (2 to 40, default 20), `seed` (default random;
  a decimal string beyond 2^53), `client_request_id`, `kind` (`video` only)
  and `count` (1 only). The keys of a JSON generation that do not apply are
  refused with the reason (`400` `unsupported_param`): `prompt`, negative
  conditioning and guidance (the engine has no CFG), pictures, videos and
  sounds to generate from, continuing and chaining, `text_encoder`,
  `from_form` and speed settings. Others get `unknown_param`. What `params`
  does not name is as a JSON generation that leaves it out.
- `params` may also give `gguf_int8_stream` (`true` or `false`; default the
  app's setting), as in a JSON generation: `true` takes the int8 weights from
  the active model's FL2VA file instead of reading its int8 cache file (from
  a Q4_K/Q8_0 GGUF, the same video; from a ComfyUI int8 safetensors, as
  stored). It is `400` `unsupported_param` when this Mac does not use the
  int8 cache compute mode or that transformer is neither kind. With a pi-H3
  adapter in `loras`, a ComfyUI int8 transformer streamed this way is
  `unsupported_combination` (`400` when `true` was sent, `409` when it is the
  app's setting). `external_conditioning.params.gguf_int8_stream` in
  `capabilities` gives the setting, `available` and `source` (`gguf`,
  `comfy_int8` or `null`). The duplicate check sees it when it is given.
- `params` may also name one pi-H3 adapter: `"loras": ["<name>"]` (a name
  from `GET /api/loras`, or `{"name"}`). It runs at its entry's strength,
  step rule and audio shift, every step whole (no denoiser reuse), and
  `steps` defaults to its own count (2 or 4; another is `400`). Other LoRAs,
  more than one, `strength`, `sampler` and `audio_shift` get `400`
  `unsupported_param`; a name not registered `unknown_lora`. The library is
  not changed. `capabilities` lists the adapters under
  `params.loras.adapters`.
- For multipart generation, an unavailable engine returns `503`
  `engine_not_ready`. Check `engine_state` in `GET /api/status` before
  retrying. The three video model codes above apply only to JSON.
- Plain MiniMax-H3 only (`409` `unsupported_model`), one generation at a time
  (`409` `busy`). The generation is planned before it is accepted (`400`
  `plan_failed`, `too_large`).
- It never reads or changes the form, the prompt or the LoRAs. The video is
  saved in the project open now. Its record has an empty prompt and
  `externalConditioning` (digest, rows, source); the rows themselves are
  not kept. The job (`GET /api/jobs/{job_id}`) has `external_conditioning`
  and, once `completed`, `result` and `outputs[].path`.
  `POST /api/cancel {"job_id"}` and the window's Stop both end it
  `cancelled`.
- A `client_request_id` resent with the same settings and rows gets the same
  job (`200`, `"duplicate": true`), with others `409`
  `client_request_id_conflict`.

### Encoding a prompt alone

`POST /api/encode/text` runs H3's own text encoder (Qwen3-VL-32B in the
model's `FL2VA/text_encoder`) on a prompt, and nothing else. The result is
the file the section above sends: the rows a generation of that prompt
without pictures reads. Sent back with the same settings and seed, it
generates the same video as the prompt. `GET /api/capabilities` describes it
under `text_encode`.

```sh
printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -X POST http://127.0.0.1:8420/api/encode/text -H @- \
    -H 'Content-Type: application/json' -d '{"prompt": "A cat plays with a ball of yarn."}'
# 202 {"job_id": "…", "kind": "text_encode", "state": "running", …}

# Once GET /api/jobs/$JOB_ID says completed (JOB_ID: the job_id above);
# -f saves nothing when the answer is an error (409 until then)
printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -f "http://127.0.0.1:8420/api/jobs/$JOB_ID/result" -H @- -o rows.safetensors
```

- The body is JSON: `prompt` (required, trimmed as `POST /api/generate`
  trims it), `text_encoder` (`standard` only: the light text encoders' rows
  are not taken back yet, `400` `unsupported_param`) and
  `client_request_id` (same request: the same job, `"duplicate": true`;
  another: `409` `client_request_id_conflict`). Video settings are not taken
  (`400` `unknown_param`): the rows do not depend on them.
- Plain MiniMax-H3 with its text encoder installed (`409`
  `unsupported_model`, `no_text_encoder`), while nothing else runs (`409`
  `busy`, also for a generation sent while a prompt is encoded). Up to 2,048
  tokens: a longer prompt ends `failed`, with the count, before the encoder
  is loaded.
- The job (`GET /api/jobs/{job_id}`) shows `progress.fraction` (the
  encoder's layers) while running and, once `completed`, `conditioning`
  (`sha256`, `rows`, `source_profile`, `target_space`, `format_version`).
  Neither the prompt nor the rows are written to disk.
- `GET /api/jobs/{job_id}/result` gives the file (`application/x-safetensors`,
  with `X-H3cApp-Rows` and `X-H3cApp-SHA256`): `embedding`, `tags` all 1 and
  the `__metadata__` above, `source_profile`
  `qwen3-vl-32b-l50-pre-final-norm`. H3cApp keeps the newest 8 files in
  memory (96 MiB together) until it quits; older ones and those from before a
  restart get `410` `result_gone`. Before `completed`: `409`.
- `POST /api/cancel {"job_id"}` lets the encoder finish its pass (seconds) and
  ends the job `cancelled` without a result.

### Latents: stopping at them, decoding them

A generation with external conditioning can stop at its latents, and latents
can be decoded alone, so a client such as ComfyUI can work between the DiT
and the VAEs. `GET /api/capabilities` describes the file under
`decode.format` (and `external_conditioning.params.output`).

```sh
printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -X POST http://127.0.0.1:8420/api/generate -H @- \
    -F 'params={"seconds": 5, "size_profile": "landscape-medium", "seed": 7, "output": "latent"};type=application/json' \
    -F 'positive_conditioning=@rows.safetensors;type=application/octet-stream'
# 202 {"job_id": "…", "kind": "latent", "state": "running", …}
# Once GET /api/jobs/$JOB_ID says completed (JOB_ID: the job_id above);
# -f saves nothing when the answer is an error (409 until then), and &&
# decodes only a file this fetch saved, never one left from before
printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -f "http://127.0.0.1:8420/api/jobs/$JOB_ID/result" -H @- -o latents.safetensors &&
printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -X POST http://127.0.0.1:8420/api/decode -H @- \
    -F 'latent=@latents.safetensors;type=application/octet-stream'
# 202 {"job_id": "…", "kind": "decode", "state": "running", "latents": {"sha256": "…", "frames": 124, …}, …}
```

- The file: safetensors with `video_latent` F32 `[24, T, H, W]`,
  `audio_latent` F32 `[32, 2, A]` and `__metadata__` with exactly
  `format_version` `1`, `latent_space` `minimax-h3-av-normalized`,
  `model_family` `minimax-h3`, `frames` (17k + 5, 22 to 362), `fps` `24`,
  `width` and `height` (16·W and 16·H, W and H even, within 768×1344), all
  as strings. T is (frames − 5) / 17 · 5 + 2 and A is frames · 5 / 3
  rounded. The values are finite and normalized, as the DiT gives them
  before the VAEs' own mean and standard deviation: ComfyUI's MiniMax H3
  latents without their batch dimension. Anything else, another key, a
  shape that does not match the frame count or size, a gap or extra bytes
  between the tensors, gets `400` `invalid_latents`. The header is at most
  64 KiB, the file at most `decode.parts.latent.max_bytes` (about 42 MB for
  362 frames at 1344×768).
- `"output": "latent"` in the params of `POST /api/generate` (multipart):
  the job (`kind` `latent`) stops once the DiT is done. No video is made or
  saved and nothing is written to the project. Once `completed` the job has
  `latents` (digest, frames, size, shapes), and
  `GET /api/jobs/{job_id}/result` gives the file
  (`application/x-safetensors`, with `X-H3cApp-SHA256`). H3cApp keeps the
  newest 8 (192 MiB together; the newest always stays) in memory until it quits, then `410`
  `result_gone`. A `-x2` size (the enlargement comes after decoding) and a
  pi-H3 adapter with a pixel head (its picture comes from the last step,
  not from the latents) get `400` `unsupported_param`. `"output": "video"`
  is the default.
- `POST /api/decode` takes `multipart/form-data` with a `latent` part
  (`application/octet-stream` or `application/x-safetensors`) and an
  optional `params` part (JSON, only `client_request_id`; the size, length
  and model family come from the file's metadata). Give each file its own
  `client_request_id`, or none: the same ID with the same latents gets the
  first job (`200`, `"duplicate": true`), with other latents `409`
  `client_request_id_conflict`. It is received as the
  conditioning is: in memory, bounded, two at once, never written to disk;
  file names are not read. Plain MiniMax-H3 only (`409`
  `unsupported_model`), its `FL2VA/video_vae` and `FL2VA/audio_vae` there
  (`409` `no_vae`), while nothing else runs (`409` `busy`; a generation
  sent while latents are decoded gets the same).
- The decode job decodes at the latents' own size and length into an MP4
  (H.265, AAC stereo) in the project open now, named `<date>_decoded.mp4`.
  Its record has `decodedLatents` (digest, frames, size) and no settings of
  its own, no seed either (`seed` is empty, and `GET /api/project`'s
  `videos[]` leave `seed` out): 設定を戻す
  and 続きを生成 say so. `GET /api/jobs/{job_id}` shows `progress.fraction`
  (the decoder's chunks), and once `completed` `outputs[].path`;
  `GET /api/jobs/{job_id}/result` gives the MP4. `POST /api/cancel
  {"job_id"}` stops it (`cancelled`). The same `client_request_id` with the
  same latents gets the same job (`"duplicate": true`), with others `409`.
- Split and whole give the same video: the latents of `"output": "latent"`
  are those of the same generation with `"output": "video"`, byte for byte,
  and decoding them gives the same frames and sound. Only the H.265 encoding
  is not repeated byte for byte (the hardware encoder gives a slightly
  different file each time, also for the same frames), so compare decoded
  frames, not MP4 files.

### Regenerating from latents

A generation with external conditioning can start from latents instead of
noise, as ComfyUI's KSampler does with `denoise`: add a `latent` part (the
file above) to `POST /api/generate`, and `"denoise"` to the params.

```sh
printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -X POST http://127.0.0.1:8420/api/generate -H @- \
    -F 'params={"steps": 8, "seed": 7, "denoise": 0.6};type=application/json' \
    -F 'positive_conditioning=@rows.safetensors;type=application/octet-stream' \
    -F 'latent=@latents.safetensors;type=application/octet-stream'
# 202 {"job_id": "…", "kind": "video", "external_conditioning": {…, "initial_latents": {"sha256": "…"}, "denoise": 0.6}, …}
```

- `denoise` is a number greater than 0 and at most 1 (default 1). `steps`
  are the steps run: the engine makes the model's own schedule for
  floor(steps / denoise) steps and runs its last steps + 1 sigmas, so
  `{"steps": 8, "denoise": 0.6}` runs the last 8 of 13 (the video starts at
  σ 0.95). The video latent goes in as (1 − σ0) · latent + σ0 · noise; at
  `denoise` 1 (σ0 1) the video starts from noise. MiniMax H3's schedule
  starts high: with 8 steps, `denoise` 0.2 starts at σ 0.76, 0.3 at 0.84,
  0.6 at 0.95 and 0.7 at 0.97. About 0.2 to 0.3 keeps a picture's
  content; from about 0.6 it is redrawn almost from noise, and a prompt
  that does not describe it makes another picture.
- The sound is not redrawn: the latents' own audio is kept as it is, at
  every step, also at `denoise` 1. Audio latents that are all zeros (as
  ComfyUI's Empty MiniMax H3 AV Latent gives) would decode to a steady hum,
  so the latent of silence (the audio VAE's encoding of a silent waveform)
  is kept instead and the sound is silent
  (`external_conditioning.params.denoise.all_zero_audio` is `silence`).
- The size and length are the latents' own: `seconds` and `size_profile`
  get `400` `unsupported_param`, as does a pi-H3 adapter in `loras` (it
  brings its own time grid). `denoise` without a `latent` part gets `400`
  `invalid_params`. Every step is evaluated whole (no step reuse).
- The output is a video, or the new latents with `"output": "latent"`.
- The latents are written to a temporary file for the engine and removed
  when the generation ends; nothing of them goes into the project. The job
  and the video's record keep their digest, frame count
  and size (`initial_latents`) and `denoise`. The duplicate check sees the
  latents' digest and `denoise` (1 and none are the same).
- The `latent` part is optional and received with the others (in memory,
  never written to disk); the body may now be as large as the conditioning
  and the largest latents together
  (`external_conditioning.max_body_bytes`).

### Encoding pictures into latents

A video with its sound, or an image, can be encoded with H3cApp's own VAEs
into the latents above, as ComfyUI's VAE Encode does: for regenerating from
them, or for a client's own nodes. Send the file as it is (`media`), or
frames already at the latents' size (`frames`).

```sh
printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -X POST http://127.0.0.1:8420/api/encode/video -H @- \
    -F 'params={"seconds": 2, "start": 1.5};type=application/json' \
    -F 'media=@clip.mp4;type=video/mp4'
# 202 {"job_id": "…", "kind": "encode_video", "state": "running", "frames": 56, "width": 672, "height": 384, …}
# Once GET /api/jobs/$JOB_ID says completed (JOB_ID: the job_id above);
# -f saves nothing when the answer is an error (409 until then)
printf 'Authorization: Bearer %s\n' "$(cat "$TOKEN_FILE")" |
  curl -f "http://127.0.0.1:8420/api/jobs/$JOB_ID/result" -H @- -o latents.safetensors
```

- `POST /api/encode/video` takes `multipart/form-data` with exactly one of
  `media` and `frames` (neither: `400` `missing_part`; both: `400`
  `invalid_params`) and an optional `params` part (JSON).
- `media`: an MP4 or QuickTime video, or a PNG or JPEG image, at most
  512 MiB, recognized by its first bytes (`application/octet-stream` or
  the matching type; anything else, a type that does not match, or a file that cannot be read gets
  `415` `unsupported_media`). The pictures are scaled to fill the size and
  centred, the overflow cropped, at 24 fps. A PNG's colour chunks
  (`cICP`, `gAMA`, `cHRM`) are applied as macOS reads it: a frame saved
  by ffmpeg, marked BT.709, is read darker than by tools that leave them
  aside (ComfyUI's Load Image), so the same picture sent as `frames` from
  such a tool gives other latents; without those chunks they are the same.
  `params`:
  `size_profile` (no `-x2`; default the medium preset of the picture's
  shape), `seconds` (1 to 15, frames as `POST /api/generate` makes them;
  default for a video as much as it has from `start`, up to 362 frames, for
  an image 5) and `start` (seconds into a video, default 0). A video
  shorter than the frames asked for gets `400` `media_too_short`. An image
  is a still: the same picture for every frame, with silence. A video's own
  sound under its frames is encoded with them (stereo, 32 kHz); a video
  without sound is encoded with silence.
- `frames`: safetensors with `frames` U8 `[F, H, W, 3]` (RGB, F = 17k + 5
  from 22 to 362, H and W multiples of 32 from 256 to 1344 within 768×1344,
  taken at 24 fps) and optionally `audio` F32 `[2, samples]` (stereo,
  channel-major, finite, at most 16 s) with `__metadata__`
  `{"sample_rate": "32000"}` (`"fps": "24"` may be given too). A shorter
  sound is filled with silence, a longer one cut. Anything else gets `400`
  `invalid_frames`; `size_profile`, `seconds` and `start` get `400`
  `unsupported_param` (the size and length are the frames' own).
- Encoding is ComfyUI's: 17-frame clips, each from a fresh causal history,
  the last filled up with copies of its final frame. Silence is encoded as
  silence, never as all-zero latents (they decode to a hum).
- The file is written to a temporary file for AVFoundation and removed when
  the job ends; frames are read where they arrived. Nothing is written to
  the project. One at a time, while nothing else runs (`409` `busy`; a
  generation sent meanwhile gets the same). Plain MiniMax-H3 only, with
  `FL2VA/video_vae` and `FL2VA/audio_vae`.
- The job (`kind` `encode_video`) has `source` (kind, digest and size of
  what was sent, `start`, the video's own size) and, once `completed`,
  `latents`; `GET /api/jobs/{job_id}/result` gives the file, held as
  `"output": "latent"` results are. `progress.fraction` counts the
  encoder's calls; `POST /api/cancel {"job_id"}` stops it between them
  (`cancelled`). The same `client_request_id` with the same file and
  settings gets the same job (`"duplicate": true`), with others `409`.
- The video encoder takes about 15 s for each 17 frames at 672×384 on an M5
  (24 GB): a 15 s video is several minutes.

### What the engine keeps between generations

`GET /api/cache` reports what the engine keeps to start the next generation
sooner. This is not the GPU memory in use: the model weights and a
generation's working memory are not in it.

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

- It is read on the engine's queue, never during a generation. While one
  runs, the answer is the reading after the previous generation
  (`"fresh": false`; `taken_at` says when).
- `conditioning` is the last prompt's (or external rows') encoded text and
  references. `refined_text` is the token refiner's output. `adaln` is the
  AdaLN schedule, kept during a batch. A prepared DiT or video decoder is
  reported as kept or not; its size is not counted.
- `keep_models_loaded` is the app's setting “Keep the video model loaded” (General settings >
  Generation, モデルの保持; it is set in the app only, also shown under
  `GET /api/capabilities` `cache`). When it is on, a generation leaves the
  prepared DiT and the video decoder loaded for the next one, and the AdaLN
  schedule too: `"keeps": "prepared_dit and video_decoder"`, and
  `kept_between_generations` lists them. A next video with the same prompt
  (the next item of a batch, a seed-only rerun) skips preparing them, a few
  seconds; a changed prompt, size, length, step count, compute mode, LoRA or
  int8 cache file prepares them again. They stay in memory between
  generations: measured 12.6 GiB (SSD streaming) and 46.6 GiB (resident) on a
  128 GB Mac, 4.7 GiB (int8 cache) on a 24 GB M5. So it can be turned on only
  on a Mac with 64 GB or more (`"available": false` below), and in the resident
  compute mode below 96 GB it keeps only the video decoder
  (`"keeps": "video_decoder"`). Generating an image or starting an upscale
  frees them first; `POST /api/cache/clear` frees them too.

`POST /api/cache/clear` frees all of it when nothing runs, and answers with the
readings before and after (`200`, `"cleared": true`, `freed_counted_bytes`).
While a generation, a batch or an int8 cache build is under way, it answers
`409` `busy`. It also answers `409` when a generation was asked for before the
engine's queue reached the clear; then nothing is freed. If other work holds
the queue for more than 10 seconds, it answers `202` `"state": "queued"`, and
`GET /api/cache` shows when the clear is done. Models, LoRAs, uploads and the
int8 cache file are not touched. The next generation encodes its text again.

## Sharing the GPU (H3cApp Prompt Helper's local LLM)

H3cApp and H3cApp Prompt Helper's local LLM (`h3_llm_worker`) share the GPU through `flock(2)` on `~/Library/Application Support/H3cApp/gpu.lock`. The worker takes it exclusively before it loads its weights and keeps it until it exits; H3cApp holds it shared while it generates, joins clips, enlarges or makes a RefMod (its windows do not stop each other). While the worker holds it, H3cApp does not start a generation, an enlargement or a RefMod and says why (`409` over the API, `problems` from `POST /api/validate`); while H3cApp holds it, the worker does not load and exits with `gpu_busy`. If either process dies, the kernel releases the lock. What the file contains (the worker's `pid` and so on) only says who holds it.
