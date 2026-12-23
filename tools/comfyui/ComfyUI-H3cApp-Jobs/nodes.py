"""ComfyUI node: a MiniMax H3 video and its sound from H3cApp, with text
conditioning made in ComfyUI (issue #19, phase 1a)."""
from . import h3capp_client as client

SIZE_PROFILES = [f"{shape}-{tier}{x2}" for shape in ("square", "landscape", "portrait")
                 for tier in ("small", "medium", "large") for x2 in ("", "-x2")]


def _interrupted():
    try:
        import comfy.model_management as mm
    except ImportError:
        return
    mm.throw_exception_if_processing_interrupted()


def _progress_bar(steps):
    try:
        from comfy.utils import ProgressBar
    except ImportError:
        return None
    bar = ProgressBar(steps)
    seen = {"state": None}

    def update(job):
        if job.get("state") != seen["state"]:
            seen["state"] = job.get("state")
            bar.update_absolute(1 if seen["state"] == "running" else steps if seen["state"] == "completed" else 0,
                                steps)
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
                   "negative conditioning, no LoRA. The MP4 is saved in the project open in H3cApp.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING", {"tooltip": "Positive conditioning from ComfyUI's MiniMax H3 "
                                                             "text encoder (CLIP Text Encode)."}),
                "seconds": ("INT", {"default": 5, "min": 1, "max": 15}),
                "size_profile": (SIZE_PROFILES, {"default": "square-medium"}),
                "steps": ("INT", {"default": 20, "min": 2, "max": 40}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
            },
            "optional": {
                "server_url": ("STRING", {"default": client.DEFAULT_URL}),
                "api_token": ("STRING", {"default": "", "tooltip": "Empty: read from H3cApp on this Mac."}),
                "timeout_seconds": ("INT", {"default": 3600, "min": 60, "max": 86400}),
            },
        }

    def generate(self, conditioning, seconds, size_profile, steps, seed, server_url=client.DEFAULT_URL,
                 api_token="", timeout_seconds=3600):
        try:
            path, job = client.run(conditioning, seconds=seconds, size_profile=size_profile, steps=steps,
                                   seed=seed, base_url=server_url, token=api_token, timeout=timeout_seconds,
                                   interrupted=_interrupted, progress=_progress_bar(steps))
        except client.H3cAppError as e:
            code = f" [{e.code}]" if e.code else ""
            raise RuntimeError(f"H3cApp{code}: {e}") from None
        print(f"H3cApp: {path}")
        return {"ui": {"text": [path]}, "result": (path, job["job_id"])}


NODE_CLASS_MAPPINGS = {"H3cAppVideoFromConditioning": H3cAppVideoFromConditioning}
NODE_DISPLAY_NAME_MAPPINGS = {"H3cAppVideoFromConditioning": "H3cApp Video from Conditioning (MiniMax H3)"}
