"""ComfyUI nodes: a MiniMax H3 video and its sound from H3cApp, with text
conditioning made in ComfyUI (issue #19, phase 1a), H3cApp's own text
encoder on a prompt, giving that conditioning (phase 1b), and H3cApp's DiT
and VAEs apart through ComfyUI's MiniMax H3 audio-video LATENT (phase 2)."""
import os

from . import h3capp_client as client

SIZE_PROFILES = [f"{shape}-{tier}{x2}" for shape in ("square", "landscape", "portrait")
                 for tier in ("small", "medium", "large") for x2 in ("", "-x2")]


def _interrupted():
    try:
        import comfy.model_management as mm
    except ImportError:
        return
    mm.throw_exception_if_processing_interrupted()


def _output_directory():
    try:
        import folder_paths
    except ImportError:
        return None
    return folder_paths.get_output_directory()


def _progress_bar(steps):
    """ComfyUI's progress bar from H3cApp's job: its "progress" (0 to 1, the
    window's bar) while it runs, or the state alone from an H3cApp without it."""
    try:
        from comfy.utils import ProgressBar
    except ImportError:
        return None
    total = 100
    bar = ProgressBar(total)

    def update(job):
        state, progress = job.get("state"), job.get("progress") or {}
        fraction = progress.get("fraction")
        if state == "completed":
            value = total
        elif state == "running" and isinstance(fraction, (int, float)):
            value = max(1, min(total - 1, int(fraction * total)))
        else:
            value = 1 if state == "running" else 0
        bar.update_absolute(value, total)
    return update


class H3cAppVideoFromConditioning:
    """Sends the positive conditioning of ComfyUI's MiniMax H3 text encoder
    to H3cApp on this Mac, which generates the video with its sound from it
    (no prompt, no text encoder of its own), and gives the saved MP4's path."""

    CATEGORY = "H3cApp"
    FUNCTION = "generate"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("video_path", "job_id")
    OUTPUT_NODE = True
    DESCRIPTION = ("Generates a MiniMax H3 video with sound in H3cApp from text conditioning made in ComfyUI "
                   "(MiniMax H3 text encoder: Qwen3-VL-32B). One positive conditioning, text only; no "
                   "negative conditioning; no LoRA but, optionally, one pi-H3 adapter registered in H3cApp "
                   "(pi_h3_adapter). The MP4 is saved in the project open in H3cApp.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING", {"tooltip": "Positive conditioning from ComfyUI's MiniMax H3 "
                                                             "text encoder (CLIP Text Encode)."}),
                "seconds": ("INT", {"default": 5, "min": 1, "max": 15, "tooltip": "Length of the video in seconds."}),
                "size_profile": (SIZE_PROFILES, {"default": "square-medium", "tooltip": "Shape and size, as in "
                                 "H3cApp: square/landscape/portrait, small/medium/large; -x2 doubles it after."}),
                "steps": ("INT", {"default": 20, "min": 2, "max": 40, "tooltip": "Denoising steps (more: slower)."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True,
                                 "tooltip": "The same seed and settings give the same video."}),
            },
            "optional": {
                "server_url": ("STRING", {"default": client.DEFAULT_URL, "tooltip": "H3cApp's local API on this "
                               "Mac. The MP4 path given back is on the Mac running H3cApp."}),
                "api_token": ("STRING", {"default": "", "tooltip": "Empty: read from H3cApp on this Mac."}),
                "timeout_seconds": ("INT", {"default": 3600, "min": 60, "max": 86400, "tooltip": "Seconds to wait "
                                    "for the video; the H3cApp job is cancelled after that."}),
                "copy_video": (["auto", "yes", "no"], {"default": "auto", "tooltip": "Download the MP4 into "
                               "ComfyUI's output folder (output/H3cApp) and give that path. auto: only when H3cApp "
                               "runs on another machine; no: give the path on the Mac running H3cApp."}),
                "pi_h3_adapter": ("STRING", {"default": "", "tooltip": "Empty: plain MiniMax H3. Or the name of a pi-H3 "
                                  "adapter registered in H3cApp (GET /api/loras), run at its own strength; set steps to "
                                  "its own count (2 or 4)."}),
                "latent": ("LATENT", {"tooltip": "Optional: start from this MiniMax H3 audio-video latent instead of "
                           "noise (as a KSampler with denoise). Its size and length are used (seconds and "
                           "size_profile are not), and its sound is kept as it is (all zeros, as Empty MiniMax H3 AV Latent "
                           "gives: the video's sound is silent)."}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 1.0, "step": 0.01, "tooltip": "With a "
                            "latent: how much of its video is redrawn, as ComfyUI's KSampler denoise (steps are the "
                            "steps run, the last ones of steps / denoise). 1: the video from noise."}),
                "gguf_int8_stream": (list(client.GGUF_INT8_STREAM_CHOICES), {"default": "app setting", "tooltip":
                                     "Experimental. on: H3cApp takes the int8 weights from its model's own file "
                                     "instead of reading its int8 cache file (no cache file needed): made from a "
                                     "Q4_K/Q8_0 GGUF as each block is read (the same video, about 1-2% slower), or a "
                                     "ComfyUI int8 safetensors model's values as stored (details differ, about as "
                                     "fast as the cache, no pi-H3 adapter). off: the cache file. app setting: as H3cApp's "
                                     "advanced settings say."}),
            },
        }

    def generate(self, conditioning, seconds, size_profile, steps, seed, server_url=client.DEFAULT_URL,
                 api_token="", timeout_seconds=3600, copy_video="auto", pi_h3_adapter="", latent=None, denoise=1.0,
                 gguf_int8_stream="app setting"):
        output = _output_directory()
        try:
            path, job = client.run(conditioning, seconds=seconds, size_profile=size_profile, steps=steps,
                                   seed=seed, base_url=server_url, token=api_token, timeout=timeout_seconds,
                                   interrupted=_interrupted, progress=_progress_bar(steps), copy_video=copy_video,
                                   output_dir=os.path.join(output, "H3cApp") if output else None,
                                   pi_h3_adapter=pi_h3_adapter, latent=latent, denoise=denoise,
                                   gguf_int8_stream=gguf_int8_stream)
        except client.H3cAppError as e:
            code = f" [{e.code}]" if e.code else ""
            raise RuntimeError(f"H3cApp{code}: {e}") from None
        print(f"H3cApp: {path}")
        return {"ui": _video_ui(path, job, output), "result": (path, job["job_id"])}


class _Nested:
    """ComfyUI's NestedTensor where ComfyUI is not there (tests): .tensors."""

    def __init__(self, tensors):
        self.tensors = list(tensors)
        self.is_nested = True


def latent_from_arrays(video, audio, dims):
    """ComfyUI's MiniMax H3 audio-video LATENT from H3cApp's float32 latents,
    as Empty MiniMax H3 AV Latent and its samplers give it: {"samples":
    NestedTensor((video [1, 24, T, H, W], audio [1, 32, 2, A]))}."""
    import torch

    latent_t, latent_h, latent_w, audio_t = dims
    v = torch.frombuffer(bytearray(video), dtype=torch.float32).view(1, 24, latent_t, latent_h, latent_w)
    a = torch.frombuffer(bytearray(audio), dtype=torch.float32).view(1, 32, 2, audio_t)
    try:
        from comfy.nested_tensor import NestedTensor
    except ImportError:
        NestedTensor = _Nested
    return {"samples": NestedTensor((v, a))}


def _video_ui(path, job, output):
    ui = {"text": [path]}
    if job.get("downloaded_to") and output and os.path.dirname(path) == os.path.join(output, "H3cApp"):
        # In ComfyUI's output folder: shown as a video, as ComfyUI's own
        # video nodes show theirs.
        ui.update(images=[{"filename": os.path.basename(path), "subfolder": "H3cApp", "type": "output"}],
                  animated=[True])
    return ui


class H3cAppLatentFromConditioning:
    """As H3cApp Video from Conditioning, but H3cApp stops after its DiT and
    gives the latents, as ComfyUI's MiniMax H3 audio-video LATENT, for
    ComfyUI's own nodes (its VAE Decode, latent upscaling) or H3cApp Decode
    Latent. Nothing is saved in H3cApp's project."""

    CATEGORY = "H3cApp"
    FUNCTION = "generate"
    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent", "job_id")
    DESCRIPTION = ("Runs H3cApp's MiniMax H3 DiT on text conditioning made in ComfyUI and gives the video and audio "
                   "latents (ComfyUI's MiniMax H3 AV latent, normalized, batch 1) without decoding them. Sizes "
                   "without -x2; plain MiniMax H3 or a pi-H3 adapter without its own pixel head.")

    @classmethod
    def INPUT_TYPES(cls):
        types = H3cAppVideoFromConditioning.INPUT_TYPES()
        required = dict(types["required"])
        required["size_profile"] = ([p for p in SIZE_PROFILES if not p.endswith("-x2")],
                                    {"default": "square-medium", "tooltip": "Shape and size, as in H3cApp: "
                                     "square/landscape/portrait, small/medium/large (no -x2: that is made after "
                                     "decoding)."})
        optional = {k: v for k, v in types["optional"].items() if k != "copy_video"}
        optional["timeout_seconds"] = ("INT", {"default": 3600, "min": 60, "max": 86400, "tooltip": "Seconds to "
                                       "wait for the latents; the H3cApp job is cancelled after that."})
        return {"required": required, "optional": optional}

    def generate(self, conditioning, seconds, size_profile, steps, seed, server_url=client.DEFAULT_URL,
                 api_token="", timeout_seconds=3600, pi_h3_adapter="", latent=None, denoise=1.0,
                 gguf_int8_stream="app setting"):
        try:
            (video, audio, dims), job = client.run(
                conditioning, seconds=seconds, size_profile=size_profile, steps=steps, seed=seed,
                base_url=server_url, token=api_token, timeout=timeout_seconds, interrupted=_interrupted,
                progress=_progress_bar(steps), pi_h3_adapter=pi_h3_adapter, output="latent", latent=latent,
                denoise=denoise, gguf_int8_stream=gguf_int8_stream)
        except client.H3cAppError as e:
            code = f" [{e.code}]" if e.code else ""
            raise RuntimeError(f"H3cApp{code}: {e}") from None
        return (latent_from_arrays(video, audio, dims), job["job_id"])


class H3cAppDecodeLatent:
    """Decodes ComfyUI's MiniMax H3 audio-video LATENT with H3cApp's own
    video and audio VAEs into an MP4 with sound, saved in the project open in
    H3cApp, and gives its path (or the downloaded copy's)."""

    CATEGORY = "H3cApp"
    FUNCTION = "decode"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("video_path", "job_id")
    OUTPUT_NODE = True
    DESCRIPTION = ("Decodes a MiniMax H3 audio-video latent (from a sampler with MiniMax H3, or H3cApp Latent from "
                   "Conditioning) with H3cApp's VAEs into an MP4 with sound. Batch 1, no noise mask, 22 to 362 "
                   "frames, within 768 x 1344. The video's record in H3cApp keeps only the latents' digest.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {"tooltip": "MiniMax H3's audio-video latent (video and audio)."}),
            },
            "optional": {
                "server_url": ("STRING", {"default": client.DEFAULT_URL, "tooltip": "H3cApp's local API. The MP4 "
                               "path given back is on the Mac running H3cApp."}),
                "api_token": ("STRING", {"default": "", "tooltip": "Empty: read from H3cApp on this Mac."}),
                "timeout_seconds": ("INT", {"default": 1800, "min": 60, "max": 86400, "tooltip": "Seconds to wait "
                                    "for the video; the H3cApp job is cancelled after that."}),
                "copy_video": (["auto", "yes", "no"], {"default": "auto", "tooltip": "Download the MP4 into "
                               "ComfyUI's output folder (output/H3cApp) and give that path. auto: only when H3cApp "
                               "runs on another machine; no: give the path on the Mac running H3cApp."}),
            },
        }

    def decode(self, latent, server_url=client.DEFAULT_URL, api_token="", timeout_seconds=1800, copy_video="auto"):
        output = _output_directory()
        try:
            path, job = client.decode(latent, base_url=server_url, token=api_token, timeout=timeout_seconds,
                                      interrupted=_interrupted, progress=_progress_bar(1), copy_video=copy_video,
                                      output_dir=os.path.join(output, "H3cApp") if output else None)
        except client.H3cAppError as e:
            code = f" [{e.code}]" if e.code else ""
            raise RuntimeError(f"H3cApp{code}: {e}") from None
        print(f"H3cApp: {path}")
        return {"ui": _video_ui(path, job, output), "result": (path, job["job_id"])}


class H3cAppEncodeVideo:
    """Encodes pictures (and their sound) with H3cApp's own video and audio
    VAEs into ComfyUI's MiniMax H3 audio-video LATENT, as ComfyUI's MiniMax
    H3 VAEs encode: for H3cApp's regeneration (latent + denoise) or
    ComfyUI's own nodes. Nothing is saved in H3cApp's project."""

    CATEGORY = "H3cApp"
    FUNCTION = "encode"
    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent", "job_id")
    DESCRIPTION = ("Encodes frames (24 fps) and their sound with H3cApp's MiniMax H3 VAEs into an audio-video latent. "
                   "The first 17k + 5 frames are used (22 to 362); a single picture becomes a still. Scaled to fill "
                   "the size and centred. Without sound, silence is encoded.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The frames, taken at 24 fps (e.g. from Load Video at 24 fps), or "
                                     "one picture for a still."}),
                "size_profile": (["auto"] + [p for p in SIZE_PROFILES if not p.endswith("-x2")],
                                 {"default": "auto", "tooltip": "The latents' size. auto: the medium size of the "
                                  "pictures' shape."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Optional: the sound under the frames (resampled to 32 kHz stereo). "
                                    "Without it, silence is encoded (not all-zero latents, which decode to a hum)."}),
                "still_seconds": ("INT", {"default": 5, "min": 1, "max": 15, "tooltip": "Length of the still made "
                                          "from a single picture."}),
                "server_url": ("STRING", {"default": client.DEFAULT_URL, "tooltip": "H3cApp's local API."}),
                "api_token": ("STRING", {"default": "", "tooltip": "Empty: read from H3cApp on this Mac."}),
                "timeout_seconds": ("INT", {"default": 1800, "min": 60, "max": 86400, "tooltip": "Seconds to wait "
                                    "for the latents; the H3cApp job is cancelled after that."}),
            },
        }

    def encode(self, images, size_profile="auto", audio=None, still_seconds=5, server_url=client.DEFAULT_URL,
               api_token="", timeout_seconds=1800):
        try:
            (video, sound, dims), job = client.encode_video(
                images, audio, size_profile=size_profile, still_seconds=still_seconds, base_url=server_url,
                token=api_token, timeout=timeout_seconds, interrupted=_interrupted, progress=_progress_bar(1))
        except client.H3cAppError as e:
            code = f" [{e.code}]" if e.code else ""
            raise RuntimeError(f"H3cApp{code}: {e}") from None
        return (latent_from_arrays(video, sound, dims), job["job_id"])


def conditioning_from_rows(bf16, rows):
    """ComfyUI's CONDITIONING for MiniMax H3 from BF16 rows, as its own text
    encoder gives it: [[float32 [1, rows, 5120], {"pooled_output": None,
    "minimax_token_tags": ones}]]."""
    import torch

    cond = torch.frombuffer(bytearray(bf16), dtype=torch.bfloat16).view(1, rows, client.WIDTH).float()
    return [[cond, {"pooled_output": None, "minimax_token_tags": torch.ones(rows, dtype=torch.long)}]]


class H3cAppTextEncode:
    """Encodes a prompt with H3cApp's own text encoder (Qwen3-VL-32B, as
    ComfyUI's MiniMax H3 text encoder) on the Mac running H3cApp, and gives
    ComfyUI's CONDITIONING: no text encoder needs to be loaded in ComfyUI."""

    CATEGORY = "H3cApp"
    FUNCTION = "encode"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    DESCRIPTION = ("Encodes the prompt with the MiniMax H3 text encoder in H3cApp (Qwen3-VL-32B) and gives "
                   "the positive conditioning, the same rows a generation of that prompt reads. Text only; "
                   "plain MiniMax-H3 with its text encoder in H3cApp.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "dynamicPrompts": False,
                                    "tooltip": "The prompt, as typed in H3cApp (up to 2,048 tokens)."}),
            },
            "optional": {
                "server_url": ("STRING", {"default": client.DEFAULT_URL, "tooltip": "H3cApp's local API."}),
                "api_token": ("STRING", {"default": "", "tooltip": "Empty: read from H3cApp on this Mac."}),
                "timeout_seconds": ("INT", {"default": 900, "min": 30, "max": 86400, "tooltip": "Seconds to "
                                    "wait for the rows; the H3cApp job is cancelled after that."}),
            },
        }

    def encode(self, text, server_url=client.DEFAULT_URL, api_token="", timeout_seconds=900):
        try:
            bf16, rows, _ = client.encode(text, base_url=server_url, token=api_token, timeout=timeout_seconds,
                                          interrupted=_interrupted, progress=_progress_bar(1))
        except client.H3cAppError as e:
            code = f" [{e.code}]" if e.code else ""
            raise RuntimeError(f"H3cApp{code}: {e}") from None
        return (conditioning_from_rows(bf16, rows),)


NODE_CLASS_MAPPINGS = {"H3cAppVideoFromConditioning": H3cAppVideoFromConditioning,
                       "H3cAppTextEncode": H3cAppTextEncode,
                       "H3cAppLatentFromConditioning": H3cAppLatentFromConditioning,
                       "H3cAppDecodeLatent": H3cAppDecodeLatent,
                       "H3cAppEncodeVideo": H3cAppEncodeVideo}
NODE_DISPLAY_NAME_MAPPINGS = {"H3cAppVideoFromConditioning": "H3cApp Video from Conditioning (MiniMax H3)",
                              "H3cAppTextEncode": "H3cApp Text Encode (MiniMax H3)",
                              "H3cAppLatentFromConditioning": "H3cApp Latent from Conditioning (MiniMax H3)",
                              "H3cAppDecodeLatent": "H3cApp Decode Latent (MiniMax H3)",
                              "H3cAppEncodeVideo": "H3cApp Encode Video (MiniMax H3)"}
