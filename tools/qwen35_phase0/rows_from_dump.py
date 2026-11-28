# A check of H3_TEXT_ROWS_FILE: the 32B's own rows, as H3_TEXT_INPUT_DUMP
# wrote them, in the file form the engine reads back. A generation from this
# file must equal the generation that made the dump.
#
#   python -I rows_from_dump.py <dump dir>     writes <dump dir>/rows_32bcopy.safetensors
import os
import sys

import numpy as np
import torch
from safetensors.torch import save_file

directory = sys.argv[1]
summary = dict(line.split() for line in open(os.path.join(directory, "inputs.txt")))
rows, width = int(summary["rows"]), int(summary["width"])
values = np.fromfile(os.path.join(directory, "rows.bf16"), dtype=np.uint16).reshape(rows, width)
tags = np.fromfile(os.path.join(directory, "tags.u8"), dtype=np.uint8)
save_file({"embedding": torch.from_numpy(values.copy()).view(torch.bfloat16),
           "tags": torch.from_numpy(tags.copy())},
          os.path.join(directory, "rows_32bcopy.safetensors"))
print("wrote", rows, "rows")
