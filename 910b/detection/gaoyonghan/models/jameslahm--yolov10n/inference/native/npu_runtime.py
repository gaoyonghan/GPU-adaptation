"""Single-device inference and synchronized forward timing."""

import json
import time

import torch
import torch_npu  # Register the Ascend device before constructing tensors.


def initialize():
    if not torch.npu.is_available():
        raise RuntimeError("Ascend device npu:0 is unavailable")
    target = torch.device("npu:0")
    torch.npu.set_device(target)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.npu.conv.allow_hf32 = False
    torch.npu.matmul.allow_hf32 = False
    return target


class ForwardTiming:
    def __init__(self):
        self.seconds = []

    def call(self, forward, *args, **kwargs):
        torch.npu.synchronize(0)
        started = time.perf_counter()
        result = forward(*args, **kwargs)
        torch.npu.synchronize(0)
        self.seconds.append(time.perf_counter() - started)
        return result

    def save(self, directory):
        (directory / "timing.json").write_text(json.dumps({
            "device": "npu:0",
            "scope": "Synchronized model forward, including first call",
            "model_calls": len(self.seconds),
            "model_call_seconds": sum(self.seconds),
            "calls_seconds": self.seconds,
        }, indent=2) + "\n")


def select_device(device="", batch=0, newline=False, verbose=True):
    if str(device) != "npu:0":
        raise ValueError(f"Expected npu:0, got {device}")
    return torch.device("npu:0")


def use_npu_profile():
    from ultralytics.utils import ops

    class AscendProfile(ops.Profile):
        def time(self):
            if self.device is not None:
                torch.npu.synchronize(self.device)
            return time.time()

    ops.Profile = AscendProfile
