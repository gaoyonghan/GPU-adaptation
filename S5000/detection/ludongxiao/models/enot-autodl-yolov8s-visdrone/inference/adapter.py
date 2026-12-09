"""Original structurally optimized ENOT x2 model, with an explicit COCO vehicle scope."""

from importlib import import_module
import os

import torch

from coco_output import read_json, sha256, write_json

VERSION = "8.0.199"
SIDE = 928
NAMES = dict(enumerate(["pedestrian", "people", "bicycle", "car", "van", "truck",
                        "tricycle", "awning-tricycle", "bus", "motor"]))
LABEL_TO_COCO = {3: 3, 8: 6, 5: 8}
COCO_CLASSES = {3: "car", 6: "bus", 8: "truck"}
ALLOWED_GLOBALS = {
    "torch.nn.modules.activation.SiLU", "torch.nn.modules.batchnorm.BatchNorm2d",
    "torch.nn.modules.container.ModuleList", "torch.nn.modules.container.Sequential",
    "torch.nn.modules.conv.Conv2d", "torch.nn.modules.loss.BCEWithLogitsLoss",
    "torch.nn.modules.pooling.MaxPool2d", "torch.nn.modules.upsampling.Upsample",
    "ultralytics.nn.modules.block.Bottleneck", "ultralytics.nn.modules.block.C2f",
    "ultralytics.nn.modules.block.DFL", "ultralytics.nn.modules.block.SPPF",
    "ultralytics.nn.modules.conv.Concat", "ultralytics.nn.modules.conv.Conv",
    "ultralytics.nn.modules.head.Detect", "ultralytics.nn.tasks.DetectionModel",
    "ultralytics.utils.IterableSimpleNamespace", "ultralytics.utils.loss.BboxLoss",
    "ultralytics.utils.loss.v8DetectionLoss", "ultralytics.utils.tal.TaskAlignedAssigner",
    "dill._dill._load_type",
}


def safe_checkpoint_type(name):
    # Static inspection found this helper only encodes the built-in set class.
    # Expose that exact type instead of allowing arbitrary dill type lookup.
    if name != "set":
        raise ValueError(f"Unexpected dill checkpoint type: {name}")
    return set


def load(root, device, categories, stage, *, visdrone=False):
    official = {row["id"]: row["name"] for row in categories}
    label_map = {key: key + 1 for key in NAMES} if visdrone else LABEL_TO_COCO
    classes = {category_id: NAMES[key] for key, category_id in label_map.items()}
    if any(official.get(key) != name for key, name in classes.items()):
        raise ValueError("Dataset category names or IDs do not match the model scope")
    cache = root / "result/.cache/ultralytics"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(cache)
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_OFFLINE", "true")
    import cv2
    import numpy as np
    import torchvision
    import ultralytics
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import SETTINGS
    from ultralytics.utils.ops import non_max_suppression, scale_boxes

    SETTINGS.update({"sync": False})
    if ultralytics.__version__ != VERSION or not torchvision.extension._has_ops():
        raise RuntimeError("Expected original Ultralytics 8.0.199 and native CPU NMS")
    weights = root / "weights"
    source = read_json(weights / "source_manifest.json")
    for name, expected in source["sha256"].items():
        if sha256(weights / name) != expected:
            raise ValueError(f"Publisher file SHA256 mismatch: {name}")
    needed = set(torch.serialization.get_unsafe_globals_in_checkpoint(weights / "best.pt"))
    if needed - ALLOWED_GLOBALS:
        raise ValueError(f"Unexpected checkpoint types: {sorted(needed - ALLOWED_GLOBALS)}")
    allowed = []
    for name in sorted(needed):
        if name == "dill._dill._load_type":
            allowed.append((safe_checkpoint_type, name))
        else:
            module, attribute = name.rsplit(".", 1)
            allowed.append(getattr(import_module(module), attribute))
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(weights / "best.pt", map_location="cpu", weights_only=True)
    model = (checkpoint.get("ema") or checkpoint["model"]).float()
    if (checkpoint["version"] != VERSION or checkpoint["train_args"]["imgsz"] != SIDE
            or model.names != NAMES or model.model[-1].nc != 10
            or model.stride.tolist() != [8.0, 16.0, 32.0]):
        raise ValueError("Unexpected ENOT x2 checkpoint configuration")
    parameters_before_fusion = sum(parameter.numel() for parameter in model.parameters())
    model = model.eval().fuse().to(device)
    letterbox = LetterBox(new_shape=(SIDE, SIDE), auto=False, scaleup=True, stride=32)
    write_json(stage / "model_info.json", dict(
        weight_revision=source["revision"], weight_sha256=source["sha256"]["best.pt"],
        weight_source_path=source["weight_source_path"], variant="ENOT neural architecture selection x2",
        training_ultralytics_version=checkpoint["version"], inference_ultralytics_version=VERSION,
        device=str(next(model.parameters()).device), dtype="float32", input_size=[SIDE, SIDE],
        original_parameters_before_fusion=parameters_before_fusion,
        nms_confidence=0.001, nms_iou=0.7, nms_max_detections=300,
        nms_multi_label=True, nms_device="cpu",
        nms_scope="All original 10 classes" if visdrone else "All original 10 classes, before COCO scope filtering",
        category_mapping=[dict(model_id=key, model_name=NAMES[key], category_id=value,
                               **{"category_name" if visdrone else "coco_name": classes[value]})
                          for key, value in label_map.items()],
        excluded_model_labels={str(key): name for key, name in NAMES.items() if key not in label_map},
        evaluation_scope=("VisDrone2019-DET val, all 10 classes" if visdrone
                          else "COCO car, bus and truck only; every selected image including negatives"),
        fusion="Original Ultralytics CPU FP32 Conv+BN inference fusion; original pruned network retained",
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
        if prediction.shape != (1, 14, 17661) or not torch.isfinite(prediction).all():
            raise ValueError("Unexpected ENOT x2 YOLOv8 output")
        rows = non_max_suppression(prediction, conf_thres=0.001, iou_thres=0.7,
                                   max_det=300, multi_label=True)[0]
        height, width = shape
        gain = SIDE / max(shape)
        padding = ((SIDE - round(width * gain)) // 2, (SIDE - round(height * gain)) // 2)
        scale_boxes((SIDE, SIDE), rows[:, :4], shape, ratio_pad=((gain, gain), padding))
        return ((label_map[int(row[5])], row[:4], row[4]) for row in rows.numpy()
                if int(row[5]) in label_map)

    return model, classes, prepare, decode
