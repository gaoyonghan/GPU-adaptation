"""Run YOLOv5n football detection and time the synchronized FP32 S5000 forward."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import torch_musa
from torch import nn

from models.common import Bottleneck, C3, Concat, Conv, SPPF
from models.experimental import attempt_load
from models.yolo import Detect, DetectionModel
from utils.augmentations import letterbox
from utils.general import non_max_suppression, scale_boxes

WEIGHTS = Path(__file__).resolve().parent / "weights/best.pt"
DEVICE = torch.device("musa:0")
SIZE = 640
WARMUP = 5
CONFIDENCE = 0.001
NMS_IOU = 0.45
MAX_DETECTIONS = 1000


def load_detector():
    # The publisher saved the checkpoint with the PyPI yolov5 module names.
    checkpoint_types = [
        (DetectionModel, "yolov5.models.yolo.DetectionModel"),
        (Detect, "yolov5.models.yolo.Detect"),
        (Bottleneck, "yolov5.models.common.Bottleneck"),
        (C3, "yolov5.models.common.C3"),
        (Concat, "yolov5.models.common.Concat"),
        (Conv, "yolov5.models.common.Conv"),
        (SPPF, "yolov5.models.common.SPPF"),
        set, nn.BatchNorm2d, nn.Conv2d, nn.MaxPool2d, nn.ModuleList, nn.Sequential, nn.SiLU, nn.Upsample,
    ]
    with torch.serialization.safe_globals(checkpoint_types):
        return attempt_load(WEIGHTS, device=torch.device("cpu")).to(DEVICE)


def load_image(path, stride):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    padded, ratio, padding = letterbox(image, (SIZE, SIZE), auto=True, stride=stride)
    chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
    tensor = torch.from_numpy(chw).unsqueeze(0).to(DEVICE, dtype=torch.float32).div_(255)
    return tensor, image.shape[:2], (ratio, padding)


@torch.inference_mode()
def predict(dataset, output):
    cv2.setNumThreads(1)
    torch.musa.set_device(DEVICE)
    torch.set_float32_matmul_precision("highest")
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False
    truth = json.loads((dataset / "annotations.json").read_bytes())
    model = load_detector()
    labels = {row["name"]: row["id"] for row in truth["categories"]}
    category_ids = [labels[model.names[index]] for index in range(len(model.names))]
    assert set(category_ids) == set(labels.values())
    stride = int(model.stride.max())
    physical_gpu = os.environ["MUSA_VISIBLE_DEVICES"]
    images = truth["images"]

    with (output / "prediction_records.jsonl").open("w") as stream:
        for index, record in enumerate(images, 1):
            path = dataset / "images" / record["file_name"]
            inputs, shape, ratio_pad = load_image(path, stride)
            assert shape == (record["height"], record["width"]), path.name
            if index == 1:
                input_shape = list(inputs.shape[-2:])
                for _ in range(WARMUP):
                    model(inputs)
            torch.musa.synchronize(DEVICE)
            started = perf_counter()
            raw = model(inputs)[0]
            torch.musa.synchronize(DEVICE)
            seconds = perf_counter() - started

            boxes, = non_max_suppression(
                raw.cpu(), conf_thres=CONFIDENCE, iou_thres=NMS_IOU,
                multi_label=False, max_det=MAX_DETECTIONS,
            )
            scale_boxes(inputs.shape[-2:], boxes[:, :4], shape, ratio_pad)
            detections = [
                {"image_id": record["id"], "category_id": category_ids[int(label)],
                 "score": score, "bbox": [left, top, right - left, bottom - top]}
                for left, top, right, bottom, score, label in boxes.tolist()
                if right > left and bottom > top
            ]
            row = {"image_id": record["id"], "file_name": record["file_name"], "detections": detections,
                   "forward_seconds": seconds, "physical_device": physical_gpu}
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            if index == 1 or index % 100 == 0 or index == len(images):
                print(f"MUSA {physical_gpu}: {index}/{len(images)}", flush=True)

    settings = {
        "device": torch.musa.get_device_name(DEVICE), "physical_device": physical_gpu,
        "batch_size": 1, "dtype": "float32", "imgsz": SIZE, "input_shape_hw": input_shape,
        "rect": True, "confidence": CONFIDENCE, "nms_iou": NMS_IOU,
        "max_detections": MAX_DETECTIONS, "warmup": WARMUP,
        "class_agnostic_nms": False, "multi_label_nms": False, "augment": False,
        "nms_device": "cpu", "torch": torch.__version__, "yolov5_revision": "915bbf294bb74c859f0b41f1c23bc395014ea679",
    }
    (output / "inference_settings.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    predict(args.dataset, args.output)
