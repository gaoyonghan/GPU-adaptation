"""Run the pinned YOLOv5 v7.0 detector with MUSA forward and upstream CPU NMS."""

import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import torchvision
from torch import nn
from torch.serialization import safe_globals

from coco_output import sha256, write_json

VENDOR = Path(__file__).resolve().parent / "vendor"
SIDE = 640
CONFIDENCE = 0.001
NMS_IOU = 0.65
MAX_DETECTIONS = 300
WEIGHT_SHA256 = "8b3b748c1e592ddd8868022e8732fde20025197328490623cc16c6f24d0782ee"


def load(root, device, categories, stage):
    os.environ["YOLOv5_AUTOINSTALL"] = "false"
    sys.path.insert(0, str(VENDOR))
    from models.common import Bottleneck, C3, Concat, Conv, SPPF
    from models.yolo import Detect, DetectionModel
    from utils.augmentations import letterbox
    from utils.general import non_max_suppression, scale_boxes

    weights = root / "weights/yolov5s.pt"
    if sha256(weights) != WEIGHT_SHA256:
        raise ValueError("YOLOv5s weights differ from the pinned Hugging Face checkpoint.")
    approved = [
        (DetectionModel, "models.yolo.Model"),
        Bottleneck, C3, Concat, Conv, Detect, SPPF,
        nn.BatchNorm2d, nn.Conv2d, nn.MaxPool2d, nn.ModuleList, nn.Sequential,
        nn.SiLU, nn.Upsample,
    ]
    with safe_globals(approved):
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model = checkpoint.get("ema") or checkpoint["model"]
    if not isinstance(model, DetectionModel) or type(model.model[-1]) is not Detect:
        raise ValueError("Expected an anchor based YOLOv5 detection checkpoint.")
    model = model.float().eval().fuse().to(device)
    if model.stride.tolist() != [8.0, 16.0, 32.0]:
        raise ValueError("Unexpected YOLOv5s detection strides.")

    names = dict(enumerate(model.names)) if isinstance(model.names, (tuple, list)) else model.names
    coco = {int(row["id"]): row["name"] for row in categories}
    ids_by_name = {name: category for category, name in coco.items()}
    if set(names) != set(range(80)) or len(coco) != 80 or set(names.values()) != set(ids_by_name):
        raise ValueError("YOLOv5s classes do not match the official COCO2017 categories.")
    coco_ids = [ids_by_name[names[index]] for index in range(80)]
    source = json.loads((weights.parent / "source_manifest.json").read_bytes())
    write_json(stage / "model_info.json", {
        "device": str(device),
        "dtype": "float32",
        "input_size": [SIDE, SIDE],
        "class_ids_in_model_order": coco_ids,
        "weight_revision": source["revision"],
        "weight_sha256": WEIGHT_SHA256,
        "source_revision": source["upstream_source"]["revision"],
        "torch_version": str(torch.__version__),
        "torchvision_version": torchvision.__version__,
        "nms": {"device": "cpu", "class_aware": True, "multi_label": True,
                "confidence": CONFIDENCE, "iou": NMS_IOU, "max_det": MAX_DETECTIONS},
    })

    def preprocess(path):
        image = cv2.imread(os.fspath(path))
        if image is None:
            raise ValueError(f"Cannot decode COCO image {path}")
        height, width = image.shape[:2]
        ratio = SIDE / max(height, width)
        if ratio != 1:
            interpolation = cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR
            image = cv2.resize(image, (int(width * ratio), int(height * ratio)), interpolation=interpolation)
        scaled_height, scaled_width = image.shape[:2]
        image, _, pad = letterbox(image, (SIDE, SIDE), auto=False, scaleup=False)
        array = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        array /= np.float32(255)
        return torch.from_numpy(array), ((height, width), ((scaled_height / height, scaled_width / width), pad))

    def decode(raw, transform, image):
        prediction = raw[0].detach().cpu()
        if prediction.ndim != 3 or prediction.shape[0] != 1 or prediction.shape[2] != 85:
            raise ValueError(f"Unexpected YOLOv5s output shape {tuple(prediction.shape)}")
        detections, = non_max_suppression(
            prediction, conf_thres=CONFIDENCE, iou_thres=NMS_IOU, multi_label=True, max_det=MAX_DETECTIONS,
        )
        image_shape, ratio_pad = transform
        if image_shape != (image["height"], image["width"]):
            raise ValueError(f"Decoded dimensions disagree with COCO metadata for image {image['id']}.")
        scale_boxes((SIDE, SIDE), detections[:, :4], image_shape, ratio_pad)
        for x1, y1, x2, y2, score, label in detections.tolist():
            yield coco_ids[int(label)], (x1, y1, x2, y2), score

    return model, coco, preprocess, decode
