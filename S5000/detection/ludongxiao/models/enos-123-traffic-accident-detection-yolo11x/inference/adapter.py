"""Run the published YOLO11x detector with MUSA forward and CPU NMS."""

from importlib import import_module
import os

import torch

from coco_output import read_json, sha256, write_json

VERSION = "8.4.21"
TRAINING_VERSION = "8.3.159"
SIDE = 512
CATEGORY = {1: "accident", 2: "vehicle"}
CONFIDENCE = 0.001
NMS_IOU = 0.7
MAX_DETECTIONS = 300
ALLOWED_GLOBALS = {
    "torch.nn.modules.activation.SiLU",
    "torch.nn.modules.batchnorm.BatchNorm2d",
    "torch.nn.modules.container.ModuleList",
    "torch.nn.modules.container.Sequential",
    "torch.nn.modules.conv.Conv2d",
    "torch.nn.modules.pooling.MaxPool2d",
    "torch.nn.modules.linear.Identity",
    "torch.nn.modules.upsampling.Upsample",
    "ultralytics.nn.modules.block.Attention",
    "ultralytics.nn.modules.block.C2PSA",
    "ultralytics.nn.modules.block.PSABlock",
    "ultralytics.nn.modules.block.SPPF",
    "ultralytics.nn.modules.block.Bottleneck",
    "ultralytics.nn.modules.block.C3k",
    "ultralytics.nn.modules.block.C3k2",
    "ultralytics.nn.modules.block.DFL",
    "ultralytics.nn.modules.conv.Concat",
    "ultralytics.nn.modules.conv.Conv",
    "ultralytics.nn.modules.conv.DWConv",
    "ultralytics.nn.modules.head.Detect",
    "ultralytics.nn.tasks.DetectionModel",
}


def load(root, device, _categories, stage):
    config_dir = root / "result/.cache/ultralytics"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))

    import cv2
    import numpy as np
    import torchvision
    import ultralytics
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import scale_boxes

    if ultralytics.__version__ != VERSION or not torchvision.extension._has_ops():
        raise RuntimeError(f"Expected Ultralytics {VERSION} and native TorchVision CPU NMS.")
    weights = root / "weights"
    source = read_json(weights / "source_manifest.json")
    for filename, expected in source["sha256"].items():
        if sha256(weights / filename) != expected:
            raise ValueError(f"Published YOLO11x file SHA-256 mismatch: {filename}")
    path = weights / source["checkpoint"]
    needed = set(torch.serialization.get_unsafe_globals_in_checkpoint(path))
    unknown = needed - ALLOWED_GLOBALS
    if unknown:
        raise ValueError(f"Unexpected checkpoint types: {sorted(unknown)}")
    allowed = []
    for name in sorted(needed):
        module, attribute = name.rsplit(".", 1)
        allowed.append(getattr(import_module(module), attribute))
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    model = (checkpoint.get("ema") or checkpoint["model"]).float()
    head = model.model[-1]
    if (
        checkpoint["version"] != TRAINING_VERSION or checkpoint["train_args"]["imgsz"] != SIDE
        or model.names != {label - 1: name for label, name in CATEGORY.items()}
        or head.nc != len(CATEGORY) or model.stride.tolist() != [8.0, 16.0, 32.0]
    ):
        raise ValueError("Unexpected model version, input size, labels or detection head.")
    model = model.eval().fuse().to(device)
    preprocess = LetterBox(new_shape=(SIDE, SIDE), auto=False, scaleup=True, stride=32)
    write_json(stage / "model_info.json", {
        "weight_revision": source["revision"],
        "weight_filename": source["checkpoint"],
        "weight_sha256": source["sha256"][source["checkpoint"]],
        "training_ultralytics_version": checkpoint["version"],
        "inference_ultralytics_version": ultralytics.__version__,
        "device": str(next(model.parameters()).device),
        "dtype": "float32",
        "input_size": [SIDE, SIDE],
        "nms_confidence": CONFIDENCE,
        "nms_iou": NMS_IOU,
        "nms_max_detections": MAX_DETECTIONS,
        "nms_device": "cpu",
        "metric_type": "bbox",
        "categories": CATEGORY,
        "training_data_path": checkpoint["train_args"]["data"],
    })

    def prepare(path):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError(f"Cannot read image: {path}")
        padded = preprocess(image=image)
        chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
        return torch.from_numpy(chw).unsqueeze(0).float().div_(255), image.shape[:2]

    def decode(raw, shape, image):
        if shape != (image["height"], image["width"]):
            raise ValueError(f"Unexpected image dimensions: {image['file_name']}")
        prediction = raw[0]
        if prediction.shape != (1, 4 + len(CATEGORY), 5376) or prediction.device != device:
            raise ValueError(f"Unexpected YOLO11x output for {image['file_name']}.")
        boxes_and_scores = prediction.detach().cpu()
        if not torch.isfinite(boxes_and_scores).all():
            raise ValueError("Non-finite bounding boxes or scores.")
        rows = non_max_suppression(
            boxes_and_scores, conf_thres=CONFIDENCE, iou_thres=NMS_IOU,
            max_det=MAX_DETECTIONS, nc=len(CATEGORY), multi_label=True, max_time_img=2.0,
        )[0]
        height, width = shape
        gain = SIDE / max(shape)
        # LetterBox puts the smaller half of odd padding at the top and left.
        pad = ((SIDE - round(width * gain)) // 2, (SIDE - round(height * gain)) // 2)
        scale_boxes((SIDE, SIDE), rows[:, :4], shape, ratio_pad=((gain, gain), pad))
        return ((int(row[5]) + 1, row[:4], row[4]) for row in rows.numpy())

    return model, CATEGORY, prepare, decode
