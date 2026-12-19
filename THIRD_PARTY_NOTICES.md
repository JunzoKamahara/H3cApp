# Third-party notices

The rectangular Morton decoder and the dynamic symmetric int8 quantization /
Metal 4 TensorOps scheduling design in `h3_shaders.metal` are adapted from
ccv's Metal FlashAttention `NAMatMulKernel` and `NAInt8MatMulKernel`,
distributed under the following BSD-3-Clause license:

Copyright (c) 2010, Liu Liu
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

- Redistributions of source code must retain the above copyright notice,
  this list of conditions and the following disclaimer.
- Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.
- Neither the name of the authors nor the names of its contributors may be
  used to endorse or promote products derived from this software without
  specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## ccv (linked into builds made with `CCV_DIR`, including the release .dmg)

The optional fast mode (高速モード) links [liuliu/ccv](https://github.com/liuliu/ccv)'s
`libccv.a` into the app, built from commit
`6a611be1aab6470ae279115ae4eaf7e01bc87135` with the patches in
[tools/ccv_eval](tools/ccv_eval/README.md). ccv itself is under the
BSD-3-Clause license reproduced above (Copyright (c) 2010, Liu Liu). ccv's
`COPYING` file also carries the licenses of the third-party code ccv bundles
(among them Apple's metal-cpp under the Apache License 2.0); builds made
with `CCV_DIR` ship that file unchanged as
`H3cApp.app/Contents/Resources/ccv-COPYING.txt`.

Parts of ccv's Metal FlashAttention kernels are marked
"Copyright (c) 2024 Philip Turner. See MIT LICENSE":

Copyright (c) 2024 Philip Turner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Real-ESRGAN (weights bundled for 2倍に拡大 / Enlarge 2x)

The AI upscalers "Real-ESRGAN 汎用" and "Real-ESRGAN アニメ" run
[xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)'s pretrained
SRVGGNetCompact models in the app (`RealESRGAN.swift`, on MPSGraph). Their
weights are bundled as `H3cApp.app/Contents/Resources/Upscalers/`, converted
to F16 safetensors by [tools/convert_realesrgan.py](tools/convert_realesrgan.py)
from the release v0.2.5.0 files `realesr-general-x4v3.pth` blended with
`realesr-general-wdn-x4v3.pth` (0.5 each, the reference script's default
denoise strength) and `realesr-animevideov3.pth`. Real-ESRGAN is distributed
under the following BSD-3-Clause license; H3cApp is not endorsed by its
authors:

BSD 3-Clause License

Copyright (c) 2021, Xintao Wang
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## SwiftVR, LightX2V and TAEHV (the "SwiftVR" upscaler; no weights bundled)

The "SwiftVR（AI動画超解像）" upscaler is the engine's own C/Metal
implementation (`h3_vsr*.c`, `h3_shaders.metal`) of the SwiftVR one-step
video restoration model: the Wan2.2-based transformer with mask-free
shifted-window attention and the Restoration-aware Autoencoder, transcribed
from the model definitions in [H-oliday/SwiftVR](https://github.com/H-oliday/SwiftVR)
(Apache License 2.0) and the streaming protocol of
[ModelTC/LightX2V](https://github.com/ModelTC/LightX2V) (Apache License 2.0),
whose autoencoder follows [madebyollin/taehv](https://github.com/madebyollin/taehv)
(MIT). No code from those projects ships in the app.

The model weights are **not bundled**. They are published separately by the
SwiftVR authors at https://huggingface.co/H-oliday/SwiftVR. The app fetches
them from the last revision of that repository whose model card declared
them under the Apache License 2.0 (revision
`5e89ae51d17b564b40cb14029002b48a83c2ff50`, 2026-09-24), checks the SHA-256
of every file against that revision's object ids, saves the Apache License
2.0 text (the project's LICENSE on GitHub) beside the weights and writes the
record (`H3VSR_PROVENANCE.json`). On 2026-10-10 the repository moved new
versions to the "SwiftVR Research License" (research and other
non-commercial use); its section 14, "Historical Releases", keeps versions
previously released under the Apache License 2.0 under that license, and the
weight files are the same objects at both revisions. The app only reads
weights the user has downloaded and converted for this Mac (the
"SwiftVRのモデルを準備" sheet, `POST /api/upscalers/swiftVR/setup`, or the
`build_vsr_cache` tool), and shows this notice, the declaring model card and
both license texts before the download. Which conditions apply to a use is
the user's judgement; the app records facts and labels nothing "commercial".


## SeedVR2 and mflux (the "SeedVR2" upscaler; no weights bundled)

The "SeedVR2（AI超解像・細部重視）" and "SeedVR2 動画（ちらつきを抑える）"
upscalers are the engine's own C/Metal implementation (`h3_seedvr2.c`,
`h3_seedvr2_vae.c`, `h3_seedvr2_video.c`, `h3_shaders.metal`) of
SeedVR2-3B, the one-step diffusion restoration model by ByteDance Seed
([ByteDance-Seed/SeedVR](https://github.com/ByteDance-Seed/SeedVR), Apache
License 2.0; the NaDiT transformer with windowed attention and the causal
3D autoencoder, run one frame at a time or on windows of 4n+1 frames),
written against the MLX implementation in
[filipstrand/mflux](https://github.com/filipstrand/mflux) (MIT) for the
single-frame path and against the official PyTorch code for the temporal
path, and checked stage by stage against them. No code from those projects
ships in the app.

The model weights are **not bundled**. The app fetches
[mlx-community/SeedVR2-3B-mlx-int8](https://huggingface.co/mlx-community/SeedVR2-3B-mlx-int8)
at revision `9dbcb304916d94b4a9769b588ea28439054ce3bb` (2026-06-06): ByteDance
Seed's SeedVR2-3B weights converted to MLX's affine 8-bit format (group 64),
whose model card declares `apache-2.0` and records the chain (ByteDance Seed
→ fp16 safetensors → MLX). The engine reads that export directly and
dequantises it on the GPU at load time; there is no converted cache. Each
file's SHA-256 is checked against that revision's object ids before and
after the download, the upstream repository's Apache License 2.0 text is
saved beside the weights (`LICENSE`, hash-checked) and the record written
(`H3VSR_PROVENANCE.json`). The app shows this notice, the declaring model
card and the license text before the download (the "SeedVR2のモデルを準備"
sheet or `POST /api/upscalers/seedVR2/setup`). Which conditions apply to a
use is the user's judgement; the app records facts and labels nothing
"commercial".

## Open-H3-Regenerate-2K and the LBH latent upscaler (the "Open-H3 再生成" upscaler; no weights bundled)

The "Open-H3 再生成" upscaler is H3's own generation run again from a clip's
latents on a larger canvas (`OpenH3Regenerate.swift`, the engine's
`initial_latent_path` / `video_sigmas` parameters), following the recipe of
NVIDIA's [Open-H3-Regenerate-2K](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K)
(code: [NVlabs/Sana, sol-engine branch](https://github.com/NVlabs/Sana/tree/sol-engine/models/Open-H3-Regenerate-2K))
without its LMS Sharp parts. The latent upscaler is the engine's own C/Metal
port (`h3_latent_upscale.c`) of LatentResizer3D from
[LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler)
(MIT), checked against the author's node. No code from those projects
ships in the app.

The weights are **not bundled**. The app fetches, from revision
`5809c33730c18b6b1c827b40974855a4288641b3` (2026-10-28) of that repository,
the merged FP32 LoRA `lora/open_h3_regenerate_2k_lora.safetensors` (rank
576: the Open-H3 refiner, ranks 0–383, with LightX2V FL2VA Turbo v1.2 and
LMS Sharp v1.0 concatenated after it), the latent upscaler
`latent_upsampler/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`
(the same object as LBH's repository; its `LICENSE` there is the Apache
License 2.0 text), `base_model/LICENSE`, `NOTICE`, `README.md` and the
merge records. Each file's SHA-256 is checked against that revision before
and after the download. The refiner is then **extracted on the user's Mac**
(`h3_lora_extract.c`: lora_A rows and lora_B columns 0–383 kept, BF16) and
the merged file deleted; nothing is redistributed, and the extraction
creates no permission. LightX2V Turbo v1.2 is applied from its own file
(`lightx2v/Minimax-h3-Turbo` at `3ec17a324ced54151364f24f8b5fb6bf7e26414f`,
the revision whose README declared `apache-2.0`), taken from the app's
LoRA folder when a copy is there and downloaded otherwise.

The repository's model card declares `license: other` /
`license_name: minimax-h3-community`, and its README states that the
refiner LoRA, the fast VAE decoder and `base_model/` follow the
[MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/6818f6c32d12b210915e44ad56a4228c2608f160/LICENSE)
(territory, use and redistribution terms included), while the components
NVIDIA did not train (the latent upscaler, the merged Turbo and LMS Sharp
LoRAs) follow their own licenses. The app shows this notice and the links
before the download (the "Open-H3 再生成のモデルを準備" sheet or
`POST /api/upscalers/openH3/setup`) and writes the record
(`H3VSR_PROVENANCE.json`: every hash, the extracted range, the license
statement). Which conditions apply to a use is the user's judgement; the
app records facts and labels nothing "commercial".

Base model notice, as the repository's `NOTICE` states it: "MiniMax H3 is
licensed under the MiniMax H3 Community License Agreement, Copyright © 2026
MiniMax. All Rights Reserved."

## Light text encoders (Qwen3-VL-2B/4B with H3cApp's keys, Qwen3.5-9B with the H3 projection and LoRA; no weights bundled)

For text-to-video, H3cApp can make H3's text conditioning with a small
model in place of H3's own text encoder (the first 50 layers of
Qwen/Qwen3-VL-32B-Instruct, which MiniMax H3 ships unchanged). The engine
runs these models with its own C/Metal code: the small Qwen3-VL as for the
32B, Qwen3.5 in `src/model/h3_qwen35_encoder.c`, written from the models'
published configurations and weights with Hugging Face transformers'
Qwen3.5 implementation (Apache-2.0) as the reference for the arithmetic; no
code from it is included. The tokenizer reads each model's own
`tokenizer.json`.

The weights are **not bundled**. The app downloads them when the user
sets up a light encoder, each file pinned by revision and SHA-256
(`TextEncoderCatalog.swift`), and keeps a record beside them
(`H3_TEXT_ENCODER_PROVENANCE.json`). Every repository's model card
declares Apache License 2.0:

| Repository | Revision | Files |
|---|---|---|
| [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | `ebb281ec70b05090aa6165b016eac8ec08e71b17` | the model as published |
| [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | `89644892e4d85e24eaac8bacfd4f463576704203` | the model as published |
| [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | the model as published, with its `LICENSE` |
| [mlx-community/Qwen3.5-9B-MLX-4bit](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit) | `938d8919941c6e7efd3c7150eff7fe9d12afa631` | the MLX 4-bit conversion as published |
| [Alissonerdx/Qwen3.5-9B-Minimax-H3](https://huggingface.co/Alissonerdx/Qwen3.5-9B-Minimax-H3) | `d47830a2576ffac2f20ff31bcf754d73250dea33` | `minimax_h3_qwen3.5_9b_projection_v2.safetensors`, `minimax_h3_qwen3.5_9b_lora_v2.safetensors` |
| [kamahara/Qwen3-VL-PK-MiniMax-H3](https://huggingface.co/kamahara/Qwen3-VL-PK-MiniMax-H3) | `7fd37b0104f3f8ed055de9b50946be33554a843a` | the three keys of `qwen3-vl/` (fitted by H3cApp's tools, `tools/qwen35_phase0/`) |

The keys follow the layout of the Plato's Key files published for MiniMax
H3 ([Alissonerdx/TE-PK-Minimax-H3](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3)),
after Hazy Research's Plato's Key; the engine also reads those files. The
ComfyUI nodes that use them (`alisson-anjos/ComfyUI-Qwen3.5-H3`,
`alisson-anjos/ComfyUI-H3-Text-Encoders`, GPL-3.0) were not used as a
source: the formulas come from the model cards and the files' own
metadata. Videos made with any text encoder remain subject to MiniMax H3's
license, as before.

## HyperFlow H3 Flash (a model family the app can import; no weights bundled)

H3cApp runs the GGUF files of [VideoRebirthAI/hyperflow-h3-flash](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash)
(checked at revision `9e9ed14b8be4b751d7517b8ca58dd199d509720c`; the FL2VA
Q4_K_M file has SHA-256
`ee251661dffdebfa4a8c2555d2967b642f0efe9f2e350830a6e5c691935e23c3`) with
the engine's own C/Metal code (`h3_hyperflow.c`, the factored and two-time
AdaLN paths in `h3_dit.c` / `h3_dit_schedule.c`). The tensor layout,
schedule and timestep mixing were taken from the repository's README and
the Apache-2.0 [Video-Rebirth/hyperflow-h3-flash](https://github.com/Video-Rebirth/hyperflow-h3-flash)
sources, and checked against reference dumps of the ComfyUI implementation
run as a tool; no code from those projects ships in the app.

The weights are **not bundled**; the user downloads or imports them. The
repository's model card declares `license: other` /
`license_name: minimax-h3-community-license-agreement`. Its `NOTICE`
states that the weights are a Model Derivative of MiniMax-H3 created by
Video Rebirth (Copyright 2026 Video Rebirth) and distributed under the
[MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/6818f6c32d12b210915e44ad56a4228c2608f160/LICENSE),
that HyperFlow H3 Flash is not an official MiniMax product and is not
affiliated with or endorsed by MiniMax, and ends "Powered by MiniMax H3."
Rechecked at revision `61f1311bb1c8fac290d1c5121f4ebbb44525f446`
(2026-11-09): `LICENSE` is byte-identical to MiniMax-H3's own (SHA-256
`59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44`), the
README states no additional terms, the `NOTICE` only adds the new ComfyUI
INT8 folders, and the FL2VA Q4_K_M file is unchanged.
The app shows the license line in its download sheets and records the model
in each video's metadata. Which conditions apply to a use is the user's
judgement; the app records facts and labels nothing "commercial".

## Pika-H3-Flex (an adapter the app can download; no weights bundled)

H3cApp runs Pika-H3-Flex
([Pika-Labs/Pika-H3-Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex),
revision `ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56`), a six-step adapter for
MiniMax H3, with the engine's own C/Metal code (the schedule in
`h3_host.c` and `h3_params.c`, the reference noise in `h3_conditioning.c`,
the LoRA path in `h3_lora.c`). On request the app downloads one of these, the
one asked for (1.96 GB each), and checks its SHA-256:

- `comfy/loras/pika_h3_flex_fl2va_comfy_bf16.safetensors`
  (`68783e6447696ec365d13c0554941e070bee4cfea13c37da52498ec4f9a53f89`)
- `comfy/loras/pika_h3_flex_ref2va_comfy_bf16.safetensors`
  (`e4d058fbd027377b925a0ee607b514ddd9037873fee3afa05d73b302e6f7f8e1`)

The weights are **not bundled**. The repository's `LICENSE` is the
[MiniMax H3 Community License Agreement](https://huggingface.co/Pika-Labs/Pika-H3-Flex/blob/ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56/LICENSE)
and its `NOTICE` carries "© 2026 Mellis, Inc.". The app shows the license and
its main terms, and asks for agreement, before the download. Which conditions
apply to a use is the user's judgement; the app records facts and labels
nothing "commercial".

## MiniMax H3 Image (the still-image model; no weights bundled)

H3cApp makes still images with MiniMax H3 Image
([MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image))
using the engine's own C/Metal code: the image VAE decoder
(`src/model/h3_image_vae.c`), the DiT's still-image paths (`h3_dit_setup.c`,
`h3_dit_block.c`, `h3_dit.c`) and the entry point (`src/core/h3_image.c`).
The model's structure, sampler and tile rules, how reference images are
presented for an edit (their sizes, the `Picture n: ` labels, the noise added
to their rows), and computing on the int8 weights as stored by rotating each
linear's input, were taken from MiniMax's published sources and from
[Anionex/h3-image-mlx](https://github.com/Anionex/h3-image-mlx)
(Apache-2.0; its Metal kernels are MIT, Copyright (c) 2026 David Dalcu),
which was also run as a tool to produce the reference outputs the engine is
checked against (`tools/image_phase0`, `tools/image_phase2`,
`tools/image_phase5`). No code from those projects ships in the app.

The weights are **not bundled**. The app downloads, after the user has read
the license notice in its setup sheet:

- from [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image)
  at revision `892de7cb61df49753bf15145a711154803a355cb` (2026-11-10): the
  ComfyUI int8 + ConvRot DiT (SHA-256
  `83eb140f1ff95c068f8a6886e6d3f3d0d4ab2e07bb2fe6d2ef992a51146ee622`) and
  the fp16 VAE (SHA-256
  `d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af`);
- from MiniMaxAI/MiniMax-H3-Image at revision
  `492fd8c4eca666f1085f57e30738c1e0d86b3439`: `vae/config.json` and
  `tokenizer/tokenizer.json`;
- the license text, `LICENSE` of MiniMaxAI/MiniMax-H3-Image at revision
  `5f90473023975e6271b0ed1dd84c4e88e4bbc6d3` (SHA-256
  `0ec3bb5e6d9e885fa2aaf15e84689e50fd51f42b53fa24d3a64ed9d8c76d423b`; it
  last changed on 2026-11-11, when the address for authorization requests
  was corrected), saved beside the weights with a record of every file's
  hash (`H3IMAGE_PROVENANCE.json`).

The text encoder is the video model's (Qwen3-VL language layers, see
above), copied from a video model already installed.

Both model cards declare `license: other` /
`license_name: minimax-h3-image-community-license-agreement`. This is the
[MiniMax-H3-Image Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/5f90473023975e6271b0ed1dd84c4e88e4bbc6d3/LICENSE),
a different agreement from the video model's. Among its terms: it applies
only in its Applicable Territory, which excludes the European Union, the
United Kingdom, the Republic of Korea and the United States of America, for
the model and for what is made with it; a prior written authorization from
MiniMax is required above 1 million USD of annualized revenue or for
Hosted Services to third parties; a commercial product or service displays
"MiniMax-H3-Image"; machine-generated content is disclosed as such when
published; the model may not be used to improve other AI models. The
notice the license gives for redistribution reads: "MiniMax-H3-Image is
licensed under the MiniMax-H3-Image Community License Agreement, Copyright
© 2026 MiniMax. All Rights Reserved."

The app shows these points and the link to the full text before the
download, marks every generated image as AI-generated in its metadata
(IPTC `DigitalSourceType` `trainedAlgorithmicMedia`, `AISystemUsed`
"MiniMax H3 Image"), and records the model in each image's record. Which
conditions apply to a use is the user's judgement; the app records facts
and labels nothing "commercial".

## P-H3-Image (a still-image model by Pruna AI; no weights bundled)

H3cApp can also make still images with P-H3-Image by Pruna AI
([PrunaAI/P-H3-Image](https://huggingface.co/PrunaAI/P-H3-Image)), which is
MiniMax H3's audio-video DiT with Pruna AI's image LoRA merged in, run on one
latent frame and two audio latents, a fine-tuned Qwen3-VL-4B text encoder
with a text connector, and a single-frame version of MiniMax H3's video VAE
decoder. The engine runs it with its own C/Metal code: the text encoder's
shape and the connector in `src/model/h3_text_encoder.c`, the decoder's
three-axis RoPE at a fixed time in `src/model/h3_image_vae.c`, and the
sampling and edits in `src/core/h3_image.c` (its vision tower through
`src/model/h3_vision_encoder.c`). What the connector reads (hidden states
13, 19, 25, 31 and the final normed one, concatenated, standardized,
projected and destandardized, the first row replaced by a sink embedding),
the decoder's time coordinate, the eight-step sigma grid, the packed
layout, and how an edit is presented and sized (`<Picture n>: ` labels,
"Edit <Picture 1>. " in front of the instruction, references within 1 to 8
megapixels, the vision tower at about a megapixel) were taken from diffusers' P-H3-Image pipeline
([huggingface/diffusers](https://github.com/huggingface/diffusers) at
`43e30028`, `src/diffusers/models/condition_embedders/condition_embedder_p_h3_image.py`,
`src/diffusers/models/autoencoders/autoencoder_kl_p_h3_image.py`,
`src/diffusers/modular_pipelines/p_h3_image/`; Apache-2.0, Copyright 2026
Pruna AI and The HuggingFace Team) and from ComfyUI (GPL-3.0; read, not
copied). The PyTorch scripts in `tools/image_phase8` that the engine is
checked against were written from those sources; they are tools, not part
of the app. No code from those projects ships in the app.

The weights are **not bundled**. The app downloads, after the user has read
the license notice in its setup sheet:

- from [PrunaAI/P-H3-Image-Comfy](https://huggingface.co/PrunaAI/P-H3-Image-Comfy)
  at revision `44a0fb73f299da1bb715bdb5ff59ce3fd3c6f543` (2026-11-03): the
  int8 + ConvRot text encoder (SHA-256
  `fb42c9ff0597e61729475d0b48b69b591ffe06d0b442a79dde22b14fadbe1c0f`) and
  VAE (SHA-256
  `583e0d43354b6b833aa9a0815a5fac831b1ef6d0c19a7eaa0616980a3dab5ffe`), and
  either the int8 + ConvRot DiT (SHA-256
  `b156fd4fe9d169e58cb2b07f9594ec740ff8f0e052d62b009e6dd034de5865e7`) or,
  for the install that uses an installed video model's FL2VA DiT (copied
  into the image model's folder), the LoRA for MiniMax H3 (SHA-256
  `0e9013ae2873e3415dcb7bb59a9677293bdbdb6f663e138a79bb9bdced00ea61`); and
  that repository's `LICENSE`, `LICENSE-APACHE` and `NOTICE`, saved beside
  the weights;
- from PrunaAI/P-H3-Image at revision
  `7f98acef503cf2bcfba821a78cb1cf1a9928b2df`: `vae/config.json` and
  `tokenizer/tokenizer.json`.

Its `LICENSE` is the MiniMax H3 Community License Agreement, byte for byte
the video model's (see above): the Excluded Territories (the European
Union, the United Kingdom, the Republic of Korea and the United States of
America), a prior written authorization above 20 million USD of yearly
revenue, "Powered by MiniMax H3" on products and services built with it,
the use restrictions of its Section V and Exhibit A, and disclosure of
machine-generated content. The parts of the text encoder that come from
Qwen3-VL-4B (Qwen team) are under the Apache License 2.0, as its `NOTICE`
says ("p-h3-image for ComfyUI, Copyright 2026 Pruna AI ... The files in this
repository were modified by Pruna AI"). The app marks every image it makes
as AI-generated in its metadata (`AISystemUsed` "P-H3-Image") and records
the model in each image's record. P-H3-Image's prompt upsampler (Qwen3.5-9B)
is not used or downloaded.

The in-progress preview of a still image (`ImageDenoisePreview.swift`) uses
two small linear maps shipped in the app (`Packaging/Previews`, one per image
model): from a latent pixel's 3x3 neighbourhood to the RGB patch the VAE
would decode it to. They were fitted by least squares
(`tools/image_preview/fit_preview.py`) on pictures the engine generated with
each model and the latents it saved beside them; no code or coefficients
were taken from elsewhere (Draw Things and ComfyUI show previews in a
similar way, but their code is GPL-3.0 and was not used).

## RefMod file format (ComfyUI-MiniMaxH3Mod)

The RefMod files the app reads and writes (`h3_refmod.c`) follow the format
of the ComfyUI node pack ComfyUI-MiniMaxH3Mod by Luisa (luisacaotica),
MIT License, https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod: the
`refmod_meta` header metadata, the `latent`/`ref_N` tensors, and the
strength, pooling and refinement arithmetic its nodes define. No code from
that project is included; the format and arithmetic were reimplemented
from its definitions so that files are interchangeable. The ready-made
RefMods published for it (for example on Hugging Face) come under their
own licenses, which the app does not check.

## H3cApp Prompt Helper (a separate app; no weights bundled)

H3cApp Prompt Helper (`native/PromptStudio`) writes prompts for H3cApp with a
local LLM: Qwen/Qwen3-VL-4B-Instruct or Qwen3-VL-2B-Instruct, the same
files H3cApp downloads for its light text encoders (see above, Apache
License 2.0). It reads them where H3cApp keeps them, checks them against
H3cApp's record, and does not change them; it downloads nothing and accepts
no license on the user's behalf. Its worker (`tools/h3_llm_worker.c`) runs
them with this repository's own C/Metal code, with no outside inference
runtime.

The instructions it gives the LLM (`Sources/StudioCore/Resources`) were
written for this app. They follow the prompt format MiniMax publishes for
H3 (the three fields, shot and cut marks, speaker and dialogue marks), but
no text of MiniMax's guides is included. The optional concise style
(`video_ryko.md`, `clip_plan_ryko.md`) was written after the ideas in
Ryko's notes on prompting H3 (`mdkberry/comfyui_workflows`,
`ryko-prompting-method.md`, no license file); none of their text is
included. Videos made from its prompts remain subject to MiniMax H3's
license.

## Sparkle (app updates; bundled as Contents/Frameworks/Sparkle.framework)

H3cApp checks for and installs its own updates with
[Sparkle](https://github.com/sparkle-project/Sparkle) 2.10.1, bundled
unchanged except that its XPC services, which a non-sandboxed app does not
use, are left out. Sparkle's license, with the licenses of the code it
includes, as distributed with it:

```text
Copyright (c) 2006-2013 Andy Matuschak.
Copyright (c) 2009-2013 Elgato Systems GmbH.
Copyright (c) 2011-2014 Kornel Lesiński.
Copyright (c) 2015-2017 Mayur Pawashe.
Copyright (c) 2014 C.W. Betts.
Copyright (c) 2014 Petroules Corporation.
Copyright (c) 2014 Big Nerd Ranch.
All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

=================
EXTERNAL LICENSES
=================

bspatch.c and bsdiff.c, from bsdiff 4.3 <http://www.daemonology.net/bsdiff/>:

Copyright 2003-2005 Colin Percival
All rights reserved

Redistribution and use in source and binary forms, with or without
modification, are permitted providing that the following conditions 
are met:
1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE AUTHOR ``AS IS'' AND ANY EXPRESS OR
IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT,
STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING
IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

--

sais.c and sais.h, from sais-lite (2010/08/07) <https://sites.google.com/site/yuta256/sais>:

The sais-lite copyright is as follows:

Copyright (c) 2008-2010 Yuta Mori All Rights Reserved.

Permission is hereby granted, free of charge, to any person
obtaining a copy of this software and associated documentation
files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use,
copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
OTHER DEALINGS IN THE SOFTWARE.

--

Portable C implementation of Ed25519, from https://github.com/orlp/ed25519

Copyright (c) 2015 Orson Peters <orsonpeters@gmail.com>

This software is provided 'as-is', without any express or implied warranty. In no event will the
authors be held liable for any damages arising from the use of this software.

Permission is granted to anyone to use this software for any purpose, including commercial
applications, and to alter it and redistribute it freely, subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the
   original software. If you use this software in a product, an acknowledgment in the product
   documentation would be appreciated but is not required.

2. Altered source versions must be plainly marked as such, and must not be misrepresented as
   being the original software.

3. This notice may not be removed or altered from any source distribution.

--

SUSignatureVerifier.m:

Copyright (c) 2011 Mark Hamlin.

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted providing that the following conditions
are met:
1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE AUTHOR ``AS IS'' AND ANY EXPRESS OR
IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT,
STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING
IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```
