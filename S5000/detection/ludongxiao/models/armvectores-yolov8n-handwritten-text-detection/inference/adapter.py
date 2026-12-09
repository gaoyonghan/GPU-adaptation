"""Run the published YOLOv8n checkpoint with its original Ultralytics version."""

from importlib import import_module
import os

import torch

from coco_output import read_json, sha256, write_json

VERSION = "8.2.2"
SIDE = 640
CATEGORY = {1: "word"}
CONFIDENCE = 0.001
NMS_IOU = 0.7
MAX_DETECTIONS = 300
DILL_LOAD_TYPE = "dill._dill._load_type"
ALLOWED_GLOBALS = {
    "torch.nn.modules.activation.SiLU",
    "torch.nn.modules.batchnorm.BatchNorm2d",
    "torch.nn.modules.container.ModuleList",
    "torch.nn.modules.container.Sequential",
    "torch.nn.modules.conv.Conv2d",
    "torch.nn.modules.loss.BCEWithLogitsLoss",
    "torch.nn.modules.pooling.MaxPool2d",
    "torch.nn.modules.upsampling.Upsample",
    "ultralytics.nn.modules.block.Bottleneck",
    "ultralytics.nn.modules.block.C2f",
    "ultralytics.nn.modules.block.DFL",
    "ultralytics.nn.modules.block.SPPF",
    "ultralytics.nn.modules.conv.Concat",
    "ultralytics.nn.modules.conv.Conv",
    "ultralytics.nn.modules.head.Detect",
    "ultralytics.nn.tasks.DetectionModel",
    "ultralytics.utils.IterableSimpleNamespace",
    "ultralytics.utils.loss.BboxLoss",
    "ultralytics.utils.loss.v8DetectionLoss",
    "ultralytics.utils.tal.TaskAlignedAssigner",
}


def checkpoint_set_type(name):
    if name != "set":
        raise ValueError(f"Unsupported type in the checkpoint: {name!r}")
    return set


def load(root, device, _categories, stage):
    config = root / "result/.cache/ultralytics"
    config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config))

    import cv2
    import numpy as np
    import torchvision
    import ultralytics
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.ops import non_max_suppression, scale_boxes

    if ultralytics.__version__ != VERSION or not torchvision.extension._has_ops():
        raise RuntimeError(f"Expected Ultralytics {VERSION} and native TorchVision CPU NMS.")

    source = read_json(root / "weights/source_manifest.json")
    weight_path = root / "weights/best.pt"
    if sha256(weight_path) != source["sha256"]:
        raise ValueError("Published Handwritten Text Detection checkpoint SHA-256 mismatch.")
    needed = set(torch.serialization.get_unsafe_globals_in_checkpoint(weight_path))
    unknown = needed - ALLOWED_GLOBALS - {DILL_LOAD_TYPE}
    if unknown:
        raise ValueError(f"Unexpected checkpoint types: {sorted(unknown)}")
    allowed = [(checkpoint_set_type, DILL_LOAD_TYPE)]
    for name in sorted(needed - {DILL_LOAD_TYPE}):
        module, attribute = name.rsplit(".", 1)
        allowed.append(getattr(import_module(module), attribute))
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(weight_path, map_location="cpu", weights_only=True)

    model = (checkpoint.get("ema") or checkpoint["model"]).float()
    if (checkpoint["version"] != VERSION or checkpoint["train_args"]["imgsz"] != SIDE
            or model.names != {0: "word"} or model.model[-1].nc != 1):
        raise ValueError("Checkpoint version, training image size or category differs from the deployment.")
    model = model.eval().fuse().to(device)
    preprocess = LetterBox(new_shape=(SIDE, SIDE), auto=False, stride=32)
    write_json(stage / "model_info.json", {
        "weight_revision": source["revision"],
        "weight_sha256": source["sha256"],
        "training_ultralytics_version": checkpoint["version"],
        "inference_ultralytics_version": ultralytics.__version__,
        "device": str(next(model.parameters()).device),
        "dtype": "float32",
        "input_size": [SIDE, SIDE],
        "nms_confidence": CONFIDENCE,
        "nms_iou": NMS_IOU,
        "nms_max_detections": MAX_DETECTIONS,
        "nms_device": "cpu",
        "category_mapping": {"0": 1},
    })

    def prepare(image):
        original = cv2.imread(str(image), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if original is None:
            raise ValueError(f"Cannot read image: {image}")
        padded = preprocess(image=original)
        chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
        return torch.from_numpy(chw).unsqueeze(0).float().div_(255), original.shape[:2]

    def decode(raw, shape, image):
        if shape != (image["height"], image["width"]):
            raise ValueError(f"Unexpected image dimensions: {image['file_name']}")
        prediction = raw[0].detach().cpu()
        if prediction.shape != (1, 5, 8400) or not torch.isfinite(prediction).all():
            raise ValueError("Unexpected YOLOv8n detection output.")
        rows = non_max_suppression(
            prediction, conf_thres=CONFIDENCE, iou_thres=NMS_IOU,
            max_det=MAX_DETECTIONS, nc=1, max_time_img=2.0,
        )[0]
        scale_boxes((SIDE, SIDE), rows[:, :4], shape)
        return ((int(item[5]) + 1, item[:4], item[4]) for item in rows.numpy())

    return model, CATEGORY, prepare, decode
