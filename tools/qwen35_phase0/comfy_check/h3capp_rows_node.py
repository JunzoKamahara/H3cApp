"""A ComfyUI node that writes a CONDITIONING to a safetensors file, to compare
the text rows a loader gives with H3cApp's (tools/compare_comfy.py). Written
for this check; it reads nothing but its input.

Output: <ComfyUI output folder>/h3capp_rows/<name>.safetensors with
"embedding_<i>" (BF16 [tokens, width]) for each entry of the conditioning
and every tensor in that entry's options as "<key>_<i>". The metadata lists
each entry's option keys and their non-tensor values.
"""
import json
import os

import torch
from safetensors.torch import save_file

import folder_paths


class H3cAppSaveConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"conditioning": ("CONDITIONING",),
                             "name": ("STRING", {"default": "rows"})}}

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "H3cApp/check"

    def save(self, conditioning, name):
        folder = os.path.join(folder_paths.get_output_directory(), "h3capp_rows")
        os.makedirs(folder, exist_ok=True)
        tensors, options = {}, {}
        for index, (rows, extra) in enumerate(conditioning):
            tensors["embedding_%d" % index] = rows[0].detach().to(torch.bfloat16).cpu().contiguous()
            options[index] = {}
            for key, value in (extra or {}).items():
                if torch.is_tensor(value):
                    tensors["%s_%d" % (key, index)] = value.detach().cpu().contiguous()
                    options[index][key] = "tensor %s %s" % (tuple(value.shape), value.dtype)
                else:
                    options[index][key] = repr(value)[:200]
        path = os.path.join(folder, name + ".safetensors")
        save_file(tensors, path, metadata={"options": json.dumps(options)})
        print("[h3capp_rows] wrote %s: %s" % (path, {k: tuple(v.shape) for k, v in tensors.items()}))
        return {}


NODE_CLASS_MAPPINGS = {"H3cAppSaveConditioning": H3cAppSaveConditioning}
NODE_DISPLAY_NAME_MAPPINGS = {"H3cAppSaveConditioning": "H3cApp: Save conditioning rows"}
