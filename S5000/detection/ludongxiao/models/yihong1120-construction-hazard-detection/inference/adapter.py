"""Original YOLO26x construction checkpoint; its Person label maps to COCO person."""

from importlib import import_module
import os

import torch

from coco_output import read_json, sha256, write_json

VERSION = "8.4.113"
TRAINING_VERSION = "8.4.105"
SIDE = 640
NAMES = dict(enumerate(["Hardhat", "Mask", "NO-Hardhat", "NO-Mask", "NO-Safety Vest", "Person",
                        "Safety Cone", "Safety Vest", "machinery", "utility pole", "vehicle"]))
CLASSES = {1: "person"}
ALLOWED_GLOBALS = {
    "torch.nn.modules.activation.SiLU", "torch.nn.modules.batchnorm.BatchNorm2d",
    "torch.nn.modules.container.ModuleList", "torch.nn.modules.container.Sequential",
    "torch.nn.modules.conv.Conv2d", "torch.nn.modules.linear.Identity",
    "torch.nn.modules.pooling.MaxPool2d", "torch.nn.modules.upsampling.Upsample",
    "ultralytics.nn.modules.block.Attention", "ultralytics.nn.modules.block.Bottleneck",
    "ultralytics.nn.modules.block.C2PSA", "ultralytics.nn.modules.block.C3k",
    "ultralytics.nn.modules.block.C3k2", "ultralytics.nn.modules.block.PSABlock",
    "ultralytics.nn.modules.block.SPPF", "ultralytics.nn.modules.conv.Concat",
    "ultralytics.nn.modules.conv.Conv", "ultralytics.nn.modules.conv.DWConv",
    "ultralytics.nn.modules.head.Detect", "ultralytics.nn.tasks.DetectionModel",
}


def load(root, device, categories, stage):
    if {row["id"]: row["name"] for row in categories}.get(1) != "person":
        raise ValueError("COCO person category 1 changed")
    cache = root / "result/.cache/ultralytics"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(cache)
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_OFFLINE", "true")
    import cv2
    import numpy as np
    import ultralytics
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import SETTINGS
    from ultralytics.utils.ops import scale_boxes

    SETTINGS.update({"sync": False})
    if ultralytics.__version__ != VERSION:
        raise RuntimeError(f"Expected publisher evaluation runtime Ultralytics {VERSION}")
    weights = root / "weights"
    source = read_json(weights / "source_manifest.json")
    for name, expected in source["sha256"].items():
        if sha256(weights / name) != expected:
            raise ValueError(f"Publisher file SHA256 mismatch: {name}")
    declared = (weights / "class_names.txt").read_text().splitlines()
    if dict(enumerate(declared)) != NAMES:
        raise ValueError("Publisher's class list differs from the deployment")
    checkpoint_path = weights / "yolo26x.pt"
    needed = set(torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint_path))
    if needed - ALLOWED_GLOBALS:
        raise ValueError(f"Unexpected checkpoint types: {sorted(needed - ALLOWED_GLOBALS)}")
    allowed = []
    for name in sorted(needed):
        module, attribute = name.rsplit(".", 1)
        allowed.append(getattr(import_module(module), attribute))
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = (checkpoint.get("ema") or checkpoint["model"]).float()
    head = model.model[-1]
    if (checkpoint["version"] != TRAINING_VERSION or checkpoint["train_args"]["imgsz"] != SIDE
            or model.names != NAMES or head.nc != 11 or not head.end2end or head.reg_max != 1
            or head.export or head.max_det != 300 or model.stride.tolist() != [8.0, 16.0, 32.0]):
        raise ValueError("Unexpected original YOLO26x configuration")
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    model = model.eval().fuse().to(device)
    letterbox = LetterBox(new_shape=(SIDE, SIDE), auto=False, scaleup=True, stride=32)
    write_json(stage / "model_info.json", dict(
        weight_revision=source["revision"], weight_sha256=source["sha256"]["yolo26x.pt"],
        weight_source_path=source["weight_source_path"], variant="YOLO26x PyTorch checkpoint",
        training_ultralytics_version=checkpoint["version"], inference_ultralytics_version=VERSION,
        device=str(next(model.parameters()).device), dtype="float32", input_size=[SIDE, SIDE],
        original_parameters_before_fusion=parameter_count, end2end=True, reg_max=1,
        confidence_threshold=0.001, max_detections=300, nms=False,
        postprocess="Original YOLO26 one-to-one global top300 inside model forward; CPU score threshold and coordinate restoration",
        fusion="Original Ultralytics CPU FP32 fusion, including end-to-end one-to-many head removal",
        category_mapping=[dict(model_id=5, model_name="Person", category_id=1, category_name="person")],
        excluded_model_labels={str(key): name for key, name in NAMES.items() if key != 5},
        evaluation_scope="COCO person only; every selected image including negatives",
    ))

    def prepare(path):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError(f"Cannot read {path}")
        padded = letterbox(image=image)
        chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
        return torch.from_numpy(chw).unsqueeze(0).float().div_(255), image.shape[:2]

    def decode(raw, shape, image):
        if shape != (image["height"], image["width"]):
            raise ValueError(f"Image dimensions changed: {image['file_name']}")
        prediction = raw[0].detach().cpu()
        if prediction.shape != (1, 300, 6) or not torch.isfinite(prediction).all():
            raise ValueError("Unexpected YOLO26 end-to-end output")
        if not torch.equal(prediction[..., 5], prediction[..., 5].round()):
            raise ValueError("Non-integer YOLO26 class received")
        rows = prediction[0]
        rows = rows[(rows[:, 4] > 0.001) & (rows[:, 5] == 5)]
        height, width = shape
        gain = SIDE / max(shape)
        padding = ((SIDE - round(width * gain)) // 2, (SIDE - round(height * gain)) // 2)
        scale_boxes((SIDE, SIDE), rows[:, :4], shape, ratio_pad=((gain, gain), padding))
        return ((1, row[:4], row[4]) for row in rows.numpy())

    return model, CLASSES, prepare, decode
