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


def install_nms():
    import torchvision

    def nms_on_cpu(boxes, scores, threshold):
        # The CPU torchvision kernel takes FP32. Half inputs convert exactly.
        return torchvision.ops.nms(boxes.float().cpu(), scores.float().cpu(), threshold).to(boxes.device)

    library = torch.library.Library("torchvision", "IMPL", "PrivateUse1")
    library.impl("nms", nms_on_cpu)
    return library


def configure_yolov5():
    from yolov5 import helpers, val
    from yolov5.utils import general

    def select(device="", batch_size=0, newline=True):
        if str(device) != "npu:0":
            raise ValueError(f"Expected npu:0, got {device}")
        return torch.device("npu:0")

    class AscendProfile(general.Profile):
        def time(self):
            torch.npu.synchronize(0)
            return time.time()

    val.select_device = select
    helpers.select_device = select
    val.Profile = AscendProfile
    return val
