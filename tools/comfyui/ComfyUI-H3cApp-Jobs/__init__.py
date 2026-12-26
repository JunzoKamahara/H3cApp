"""ComfyUI-H3cApp-Jobs: MiniMax H3 videos from H3cApp on this Mac."""
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

# js/h3capp_video_preview.js: a run that returns no video takes the previous
# run's video player away from the node.
WEB_DIRECTORY = "./js"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
