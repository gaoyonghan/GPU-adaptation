"""Use the frozen YOLOv8 framework with an Ascend PyTorch backend."""

import os
from pathlib import Path
import sys
from time import perf_counter

from npu_runtime import initialize, torch

NMS_LIBRARY = None


def setup():
    from importlib import import_module

    bundled_overlay = Path(sys.prefix) / "overlays" / "npu-ultralytics8043"
    default_overlay = bundled_overlay if bundled_overlay.is_dir() else Path(sys.prefix).parent / "npu-ultralytics8043"
    overlay = Path(os.environ.get("LEGACY_ULTRALYTICS_ROOT", default_overlay)).resolve()
    sys.path.insert(0, str(overlay))
    import ultralytics
    import torchvision

    if ultralytics.__version__ != "8.0.43":
        raise RuntimeError(f"Expected legacy Ultralytics 8.0.43 in {overlay}")
    device = initialize()

    def select_device(requested, *args, **kwargs):
        if str(requested) != str(device):
            raise ValueError(f"Expected {device}, got {requested}")
        return device

    for name in ("ultralytics.yolo.engine.validator", "ultralytics.yolo.engine.predictor"):
        import_module(name).select_device = select_device

    def nms(boxes, scores, threshold):
        return torchvision.ops.nms(boxes.cpu(), scores.cpu(), threshold).to(boxes.device)

    global NMS_LIBRARY
    NMS_LIBRARY = torch.library.Library("torchvision", "IMPL", "PrivateUse1")
    NMS_LIBRARY.impl("nms", nms)

    from ultralytics.yolo.utils.ops import Profile

    def time():
        torch.npu.synchronize(device)
        return perf_counter()

    Profile.time = staticmethod(time)
    return device


def track_forward(module, timing):
    def start(model, args):
        if args[0].device != torch.device("npu:0"):
            raise RuntimeError(f"Unexpected input device: {args[0].device}")
        torch.npu.synchronize(0)
        model.forward_started = perf_counter()

    def finish(model, args, output):
        torch.npu.synchronize(0)
        timing.seconds.append(perf_counter() - model.forward_started)

    module.register_forward_pre_hook(start)
    module.register_forward_hook(finish)
