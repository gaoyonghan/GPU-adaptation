
"""Register the MUSA device and execute the selected native entry point."""
from pathlib import Path
import hashlib
import runpy
import sys

import torch
import torch_musa

if not hasattr(hashlib, "file_digest"):
    def file_digest(stream, name):
        digest = hashlib.new(name)
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest

    hashlib.file_digest = file_digest

torch.musa.set_device(0)
torch.set_float32_matmul_precision("highest")
torch.backends.musa.matmul.allow_tf32 = False
torch.backends.mudnn.allow_tf32 = False

entry = Path(sys.argv[1])
sys.argv = [str(entry), *sys.argv[2:]]
sys.path.insert(0, str(entry.parent))
runpy.run_path(str(entry), run_name="__main__")

