"""Ascend device initialization for the detection runner."""

import torch
import torch_musa  # Registers the torch.musa backend.


def device():
    target = torch.device("musa:0")
    if not torch.musa.is_available():
        raise RuntimeError("Ascend device musa:0 is unavailable.")
    torch.musa.set_device(target)
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    return target
