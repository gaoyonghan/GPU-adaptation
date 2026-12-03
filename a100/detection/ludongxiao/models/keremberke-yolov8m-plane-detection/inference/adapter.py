"""Published YOLOv8m plane weights; model label 0 maps to COCO airplane 5."""

from importlib import import_module
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from coco_output import read_json, sha256, write_json

VERSION = "8.0.21"
SIDE = 640
CATEGORIES = {0: "planes"}
COCO_CATEGORIES = {5: "airplane"}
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
    "torch.nn.modules.upsampling.Upsample",
    "ultralytics.nn.modules.Bottleneck",
    "ultralytics.nn.modules.C2f",
    "ultralytics.nn.modules.Concat",
    "ultralytics.nn.modules.Conv",
    "ultralytics.nn.modules.DFL",
    "ultralytics.nn.modules.Detect",
    "ultralytics.nn.modules.SPPF",
    "ultralytics.nn.tasks.DetectionModel",
    "ultralytics.yolo.utils.IterableSimpleNamespace",
}


def load(root, device, _categories, stage, *, original_dataset=False):
    classes = CATEGORIES if original_dataset else COCO_CATEGORIES
    category_id, category_name = next(iter(classes.items()))
    official_categories = {row["id"]: row["name"] for row in _categories}
    if official_categories.get(category_id) != category_name:
        raise ValueError(f"Expected dataset category {category_id}: {category_name}.")
    config_dir = root / "result/.cache/ultralytics"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config_dir)
    settings = config_dir / "settings.yaml"
    if not settings.exists():
        # The 8.0.21 loader expects these keys in its original order and types.
        settings_data = {
            "datasets_dir": str(root.parents[3] / "dataset"),
            "weights_dir": str(root / "weights"),
            "runs_dir": str(root / "result"),
            "sync": False,
            "uuid": 0,
            "settings_version": "0.0.1",
        }
        with TemporaryDirectory(dir=config_dir) as temporary:
            staged = Path(temporary) / settings.name
            write_json(staged, settings_data)  # JSON is valid YAML.
            staged.replace(settings)

    import cv2
    import numpy as np
    import torchvision
    import ultralytics
    from ultralytics.yolo.data.augment import LetterBox
    from ultralytics.yolo.utils.ops import non_max_suppression, scale_boxes

    if ultralytics.__version__ != VERSION or not torchvision.extension._has_ops():
        raise RuntimeError(f"Expected Ultralytics {VERSION} and native TorchVision CPU NMS.")
    weights = root / "weights"
    source = read_json(weights / "source_manifest.json")
    for filename, expected in source["sha256"].items():
        if sha256(weights / filename) != expected:
            raise ValueError(f"Published model file SHA-256 mismatch: {filename}")
    exported = read_json(weights / "config.json")
    if exported["input_size"] != SIDE or exported["ultralytics_version"] != VERSION:
        raise ValueError("Unexpected publisher configuration.")

    checkpoint_path = weights / "best.pt"
    needed = set(torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint_path))
    unknown = needed - ALLOWED_GLOBALS
    if unknown:
        raise ValueError(f"Unexpected checkpoint types: {sorted(unknown)}")
    allowed = []
    for name in sorted(needed):
        module, attribute = name.rsplit(".", 1)
        allowed.append(getattr(import_module(module), attribute))
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    model = (checkpoint.get("ema") or checkpoint["model"]).float()
    if (
        checkpoint["version"] != VERSION or checkpoint["train_args"]["imgsz"] != SIDE
        or model.names != CATEGORIES or model.model[-1].nc != len(CATEGORIES)
    ):
        raise ValueError("Checkpoint version, image size or categories differ from the deployment.")
    model = model.eval().fuse().to(device)
    preprocess = LetterBox(new_shape=(SIDE, SIDE), auto=False, scaleup=True, stride=32)
    write_json(stage / "model_info.json", {
        "weight_revision": source["revision"],
        "weight_sha256": source["sha256"]["best.pt"],
        "training_ultralytics_version": checkpoint["version"],
        "inference_ultralytics_version": ultralytics.__version__,
        "device": str(next(model.parameters()).device),
        "dtype": "float32",
        "input_size": [SIDE, SIDE],
        "nms_confidence": CONFIDENCE,
        "nms_iou": NMS_IOU,
        "nms_max_detections": MAX_DETECTIONS,
        "nms_multi_label": True,
        "nms_device": "cpu",
        "category_mapping": [{"model_id": 0, "model_name": "planes", "category_id": category_id,
                              "category_name": category_name}],
        "evaluation_scope": ("Overhead Plane Detector v4 valid, all 50 images" if original_dataset
                             else "COCO airplane only; all selected images including negatives"),
        "fusion": "Original Ultralytics CPU FP32 Conv+BN inference fusion before device transfer",
        "math_settings": {"dtype": "float32", "batch_size": 1, "float32_matmul_precision": torch.get_float32_matmul_precision()},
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
        prediction = raw[0].detach().cpu()
        if prediction.shape != (1, 4 + len(CATEGORIES), 8400) or not torch.isfinite(prediction).all():
            raise ValueError(f"Unexpected YOLOv8m plane output for {image['file_name']}.")
        rows = non_max_suppression(
            prediction, conf_thres=CONFIDENCE, iou_thres=NMS_IOU,
            max_det=MAX_DETECTIONS, multi_label=True,
        )[0]
        height, width = shape
        gain = SIDE / max(shape)
        # Match the integer top and left padding used by LetterBox.
        padding = ((SIDE - round(width * gain)) // 2, (SIDE - round(height * gain)) // 2)
        scale_boxes((SIDE, SIDE), rows[:, :4], shape, ratio_pad=((gain, gain), padding))
        if rows.numel() and not torch.all(rows[:, 5] == 0):
            raise ValueError("Unexpected model label; only planes label 0 is permitted.")
        return ((category_id, row[:4], row[4]) for row in rows.numpy())

    return model, classes, prepare, decode
