import time
import json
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


class ForwardTiming:
    def __init__(self):
        self.seconds = []

    def call(self, forward, *args, **kwargs):
        torch.musa.synchronize(0)
        started = time.perf_counter()
        result = forward(*args, **kwargs)
        torch.musa.synchronize(0)
        self.seconds.append(time.perf_counter() - started)
        return result

    def save(self, directory):
        (directory / "timing.json").write_text(json.dumps({
            "device": "musa:0",
            "scope": "Synchronized model forward, including first call",
            "model_calls": len(self.seconds),
            "model_call_seconds": sum(self.seconds),
            "calls_seconds": self.seconds,
        }, indent=2) + "\n")

