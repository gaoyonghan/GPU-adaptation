"""Original YOLOv8x checkpoint with the publisher's Ultralytics runtime."""

from importlib import import_module
import os

import torch

from coco_output import sha256, write_json
from visdrone_scope import NAMES, keep_boxes

REVISION = "32ca8eff6df96e2356e2dd0cb2cc9dc5f466ce4d"
WEIGHT_SHA256 = "361e1883f906f45a9780d7c6e57d9e82506a887468542093ca49cc5df59d5a4c"
VERSION = "8.0.43"
SIDE = 640
ALLOWED_GLOBALS = {
    "ultralytics.nn.tasks.DetectionModel",
    "ultralytics.yolo.utils.IterableSimpleNamespace",
    "ultralytics.nn.modules.Bottleneck",
    "ultralytics.nn.modules.C2f",
    "ultralytics.nn.modules.Concat",
    "ultralytics.nn.modules.Conv",
    "ultralytics.nn.modules.DFL",
    "ultralytics.nn.modules.Detect",
    "ultralytics.nn.modules.SPPF",
    "torch.nn.modules.activation.SiLU",
    "torch.nn.modules.batchnorm.BatchNorm2d",
    "torch.nn.modules.container.ModuleList",
    "torch.nn.modules.container.Sequential",
    "torch.nn.modules.conv.Conv2d",
    "torch.nn.modules.pooling.MaxPool2d",
    "torch.nn.modules.upsampling.Upsample",
}


def load(root, device, _categories, stage):
    config = root / "result/.cache/ultralytics"
    config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config))
    import cv2
    import numpy as np
    import torchvision
    import ultralytics
    from ultralytics.yolo.data.augment import LetterBox
    from ultralytics.yolo.utils.ops import non_max_suppression, scale_boxes

    if ultralytics.__version__ != VERSION or not torchvision.extension._has_ops():
        raise RuntimeError("Expected Ultralytics 8.0.43 and native TorchVision CPU NMS.")
    path = root / "weights/best.pt"
    if sha256(path) != WEIGHT_SHA256:
        raise ValueError("Published VisDrone checkpoint SHA-256 mismatch.")
    needed = torch.serialization.get_unsafe_globals_in_checkpoint(path)
    unknown = set(needed) - ALLOWED_GLOBALS
    if unknown:
        raise ValueError(f"Unexpected checkpoint types: {sorted(unknown)}")
    allowed = []
    for name in needed:
        module, attr = name.rsplit(".", 1)
        allowed.append(getattr(import_module(module), attr))
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    model = (checkpoint.get("ema") or checkpoint["model"]).float()
    if model.model[-1].nc != len(NAMES) or model.names != dict(enumerate(NAMES)):
        raise ValueError(f"Unexpected VisDrone categories: {model.names}")
    classes = dict(enumerate(NAMES, start=1))
    model = model.eval().fuse().to(device)
    preprocess = LetterBox(new_shape=(SIDE, SIDE), auto=False, stride=32)
    write_json(stage / "model_info.json", {
        "weight_revision": REVISION,
        "weight_sha256": WEIGHT_SHA256,
        "training_ultralytics_version": checkpoint.get("version"),
        "inference_ultralytics_version": ultralytics.__version__,
        "device": str(next(model.parameters()).device),
        "dtype": "float32",
        "input_size": [SIDE, SIDE],
        "nms_confidence": 0.001,
        "nms_iou": 0.7,
        "nms_max_detections": 1000,
        "nms_device": "cpu",
        "category_mapping": "checkpoint label + 1",
        "visdrone_ignore_rule": "Drop detections with >= 50% of box area in a native category-0 ignored region union.",
    })

    def prepare(image):
        original = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if original is None:
            raise ValueError(f"Cannot read image: {image}")
        padded = preprocess(image=original)
        chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
        return torch.from_numpy(chw).unsqueeze(0).float().div_(255), original.shape[:2]

    def decode(raw, shape, image):
        if shape != (image["height"], image["width"]):
            raise ValueError(f"Unexpected image dimensions: {image['file_name']}")
        prediction = raw[0] if isinstance(raw, (tuple, list)) else raw
        prediction = prediction.detach().cpu()
        if prediction.shape != (1, 4 + len(NAMES), 8400) or not torch.isfinite(prediction).all():
            raise ValueError("Unexpected YOLOv8x output.")
        rows = non_max_suppression(prediction, conf_thres=0.001, iou_thres=0.7,
                                   multi_label=True, max_det=1000, nc=len(NAMES), max_time_img=2.0)[0]
        if not len(rows):
            return ()
        scale_boxes((SIDE, SIDE), rows[:, :4], shape)
        values = rows.numpy()
        bounds = values[:, :4].copy()
        bounds[:, 2:4] -= bounds[:, :2]
        kept = keep_boxes(bounds, image.get("visdrone_ignore_regions"), *shape)
        return ((int(item[5]) + 1, item[:4], item[4]) for item in values[kept])

    return model, classes, prepare, decode
