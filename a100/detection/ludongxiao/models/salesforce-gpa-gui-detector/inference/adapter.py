"""Load the published YOLO detector and adapt its output to original-image boxes."""

from importlib import import_module
import os

import torch

from coco_output import sha256, write_json

WEIGHT_REVISION = "2115c3ca5af391708dcc11e7cb765690b911c72a"
WEIGHT_SHA256 = "dd404f25b7f329998c7ed97a67827a174dd626dc2683f6844ab33a5219c05f71"
ULTRALYTICS_VERSION = "8.3.202"
IMAGE_SIZE = 640
CONFIDENCE = 0.05
NMS_IOU = 0.7
MAX_DETECTIONS = 300
ALLOWED_GLOBALS = {
    "torch.nn.modules.activation.SiLU",
    "torch.nn.modules.batchnorm.BatchNorm2d",
    "torch.nn.modules.container.ModuleList",
    "torch.nn.modules.container.Sequential",
    "torch.nn.modules.conv.Conv2d",
    "torch.nn.modules.linear.Identity",
    "torch.nn.modules.pooling.MaxPool2d",
    "torch.nn.modules.upsampling.Upsample",
    "ultralytics.nn.modules.block.Attention",
    "ultralytics.nn.modules.block.Bottleneck",
    "ultralytics.nn.modules.block.C2PSA",
    "ultralytics.nn.modules.block.C3k",
    "ultralytics.nn.modules.block.C3k2",
    "ultralytics.nn.modules.block.DFL",
    "ultralytics.nn.modules.block.PSABlock",
    "ultralytics.nn.modules.block.SPPF",
    "ultralytics.nn.modules.conv.Concat",
    "ultralytics.nn.modules.conv.Conv",
    "ultralytics.nn.modules.conv.DWConv",
    "ultralytics.nn.modules.head.Detect",
    "ultralytics.nn.tasks.DetectionModel",
}


def load_checkpoint(path):
    if sha256(path) != WEIGHT_SHA256:
        raise ValueError(f"Salesforce checkpoint SHA-256 mismatch: {path}")
    required = torch.serialization.get_unsafe_globals_in_checkpoint(path)
    unknown = set(required) - ALLOWED_GLOBALS
    if unknown:
        raise ValueError(f"Unexpected checkpoint globals: {sorted(unknown)}")
    allowed = []
    for name in required:
        module, symbol = name.rsplit(".", 1)
        allowed.append(getattr(import_module(module), symbol))
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True)


def load(root, device, _coco_categories, stage):
    config = root / "result/.cache/ultralytics"
    config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config))
    import cv2
    import numpy as np
    import torchvision
    import ultralytics
    from ultralytics.data.augment import LetterBox
    from ultralytics.nn.modules.head import Detect
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import scale_boxes

    if ultralytics.__version__ != ULTRALYTICS_VERSION:
        raise RuntimeError(f"Expected Ultralytics {ULTRALYTICS_VERSION}; found {ultralytics.__version__}.")
    if not torchvision.extension._has_ops():
        raise RuntimeError("TorchVision native CPU NMS is unavailable.")

    weight = root / "weights/model.pt"
    checkpoint = load_checkpoint(weight)
    model = (checkpoint.get("ema") or checkpoint["model"]).float()
    head = model.model[-1]
    classes = dict(model.names)
    if (
        not isinstance(head, Detect) or getattr(head, "end2end", False)
        or not classes or set(classes) != set(range(head.nc))
    ):
        raise ValueError("Unexpected detection head or model category mapping.")
    for module in model.modules():
        if hasattr(module, "inplace"):
            module.inplace = True
        if isinstance(module, torch.nn.Upsample) and not hasattr(module, "recompute_scale_factor"):
            module.recompute_scale_factor = None

    model = model.eval().fuse(verbose=False)
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("The fused model contains non-finite values.")
    stride = int(model.stride.max())
    parameters = sum(parameter.numel() for parameter in model.parameters())
    model = model.to(device)
    letterbox = LetterBox(new_shape=(IMAGE_SIZE, IMAGE_SIZE), auto=True, stride=stride)

    write_json(stage / "model_info.json", {
        "weight_revision": WEIGHT_REVISION,
        "weight_sha256": WEIGHT_SHA256,
        "checkpoint_ultralytics_version": checkpoint.get("version"),
        "inference_ultralytics_version": ultralytics.__version__,
        "checkpoint_image_size": checkpoint.get("train_args", {}).get("imgsz"),
        "model_scale": model.yaml.get("scale"),
        "fused_parameters": parameters,
        "stride": stride,
        "forward_device": str(next(model.parameters()).device),
        "dtype": "float32",
        "confidence": CONFIDENCE,
        "nms_iou": NMS_IOU,
        "max_detections": MAX_DETECTIONS,
        "image_size": IMAGE_SIZE,
        "rectangular_padding": True,
        "nms_device": "cpu",
    })

    def prepare(path):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode image: {path}")
        padded = letterbox(image=image)
        chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
        tensor = torch.from_numpy(chw).unsqueeze(0).float().div_(255)
        return tensor, (image.shape[:2], padded.shape[:2])

    def decode(raw, transform, image):
        original_shape, input_shape = transform
        if original_shape != (image["height"], image["width"]):
            raise ValueError(f"Unexpected image dimensions: {image['file_name']}")
        decoded = raw[0] if isinstance(raw, (tuple, list)) else raw
        if decoded.ndim != 3 or decoded.shape[:2] != (1, 4 + len(classes)) or decoded.dtype != torch.float32:
            raise ValueError("Unexpected FP32 predictions from the detector head.")
        decoded = decoded.detach().cpu()
        if not torch.isfinite(decoded).all():
            raise ValueError(f"Non-finite predictions: {image['file_name']}")
        boxes = non_max_suppression(
            decoded, conf_thres=CONFIDENCE, iou_thres=NMS_IOU, max_det=MAX_DETECTIONS,
        )[0]
        if len(boxes):
            scale_boxes(input_shape, boxes[:, :4], original_shape)
        return ((int(row[5]), row[:4], row[4]) for row in boxes.numpy())

    return model, classes, prepare, decode
