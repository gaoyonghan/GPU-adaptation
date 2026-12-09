"""Run the converted Core ML detection graph on MUSA."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import torch_musa
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes

MODEL = Path(__file__).resolve().parent / "weights/yolo11n_from_coreml.torchscript"
DEVICE = torch.device("musa:0")
SIZE = 640
WARMUP = 5
CONFIDENCE = 0.001
NMS_IOU = 0.45
MAX_DETECTIONS = 300


def prepare_image(path, letterbox):
    original = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    padded = letterbox(image=original)
    rgb = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
    return torch.from_numpy(rgb)[None], original.shape[:2]


def coco_boxes(confidences, normalized, image, category_ids):
    # The package emits RGB-relative center coordinates and scores for 80 classes.
    predictions = torch.cat((normalized.cpu() * SIZE, confidences.cpu()), dim=1).T[None]
    boxes, = non_max_suppression(
        predictions, conf_thres=CONFIDENCE, iou_thres=NMS_IOU,
        agnostic=False, multi_label=False, max_det=MAX_DETECTIONS,
    )
    scale_boxes((SIZE, SIZE), boxes[:, :4], (image["height"], image["width"]))
    return [
        {"image_id": image["id"], "category_id": category_ids[int(label)], "score": score,
         "bbox": [left, top, right - left, bottom - top]}
        for left, top, right, bottom, score, label in boxes.tolist()
        if right > left and bottom > top
    ]


@torch.inference_mode()
def predict(dataset, images, categories, output):
    cv2.setNumThreads(1)
    torch.musa.set_device(DEVICE)
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    model = torch.jit.load(str(MODEL), map_location="cpu").eval().to(DEVICE)
    provenance = json.loads(MODEL.with_suffix(".json").read_bytes())
    assert len(provenance["class_names"]) == 80 and provenance["coreml_nms"]["per_class"]
    ids = {item["name"]: item["id"] for item in categories}
    category_ids = [ids[name] for name in provenance["class_names"]]
    device = os.environ["MUSA_VISIBLE_DEVICES"]
    letterbox = LetterBox(new_shape=(SIZE, SIZE), auto=False)
    output.mkdir(parents=True, exist_ok=True)

    with (output / "prediction_records.jsonl").open("w") as stream:
        for index, image in enumerate(images, 1):
            inputs, shape = prepare_image(dataset / "val2017" / image["file_name"], letterbox)
            assert shape == (image["height"], image["width"]), image["file_name"]
            pixels = inputs.to(DEVICE, dtype=torch.float32)
            if index == 1:
                for _ in range(WARMUP):
                    model(pixels)
            torch.musa.synchronize(DEVICE)
            started = perf_counter()
            confidences, coordinates = model(pixels)
            torch.musa.synchronize(DEVICE)
            seconds = perf_counter() - started

            detections = coco_boxes(confidences, coordinates, image, category_ids)
            row = {"image_id": image["id"], "file_name": image["file_name"], "detections": detections,
                   "forward_seconds": seconds, "physical_device": device}
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            if index == 1 or index % 100 == 0 or index == len(images):
                print(f"MUSA {device}: {index}/{len(images)}", flush=True)

    settings = {
        "device": torch.musa.get_device_name(DEVICE), "physical_device": device,
        "batch_size": 1, "graph_dtype": provenance["graph_dtype"], "imgsz": SIZE,
        "rect": False, "confidence": CONFIDENCE, "nms_iou": NMS_IOU, "max_detections": MAX_DETECTIONS,
        "class_agnostic_nms": False, "multi_label_nms": False, "nms_device": "cpu",
        "warmup_per_device": WARMUP, "torch": torch.__version__, "runtime": "TorchScript on MUSA",
    }
    (output / "inference_settings.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    data = json.loads((args.dataset / "annotations/instances_val2017.json").read_bytes())
    predict(args.dataset, data["images"][args.start:args.stop], data["categories"], args.output)
