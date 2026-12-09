"""Use the frozen YOLOv8 framework with an Ascend PyTorch backend."""

import os
from pathlib import Path
import sys
from time import perf_counter

from npu_runtime import initialize, torch


def setup():
    from importlib import import_module

    bundled_overlay = Path(sys.prefix) / "overlays" / "npu-ultralytics8043"
    default_overlay = bundled_overlay if bundled_overlay.is_dir() else Path(sys.prefix).parent / "npu-ultralytics8043"
    overlay = Path(os.environ.get("LEGACY_ULTRALYTICS_ROOT", default_overlay)).resolve()
    sys.path.insert(0, str(overlay))
    import ultralytics

    if ultralytics.__version__ != "8.0.43":
        raise RuntimeError(f"Expected legacy Ultralytics 8.0.43 in {overlay}")
    device = initialize()

    def select_device(requested, *args, **kwargs):
        if str(requested) != str(device):
            raise ValueError(f"Expected {device}, got {requested}")
        return device

    for name in ("ultralytics.yolo.engine.validator", "ultralytics.yolo.engine.predictor"):
        import_module(name).select_device = select_device

    from ultralytics.yolo.utils import ops

    original_nms = ops.non_max_suppression

    def non_max_suppression(prediction, *args, **kwargs):
        if isinstance(prediction, (list, tuple)):
            prediction = prediction[0]
        # The old implementation sorts a strided score view before invoking torchvision NMS.
        detections = original_nms(prediction.cpu(), *args, **kwargs)
        return [result.to(prediction.device) for result in detections]

    ops.non_max_suppression = non_max_suppression

    def time():
        torch.musa.synchronize(device)
        return perf_counter()

    ops.Profile.time = staticmethod(time)
    return device


def track_forward(module, timing):
    def start(model, args):
        if args[0].device != torch.device("musa:0"):
            raise RuntimeError(f"Unexpected input device: {args[0].device}")
        torch.musa.synchronize(0)
        model.forward_started = perf_counter()

    def finish(model, args, output):
        torch.musa.synchronize(0)
        timing.seconds.append(perf_counter() - model.forward_started)

    module.register_forward_pre_hook(start)
    module.register_forward_hook(finish)
