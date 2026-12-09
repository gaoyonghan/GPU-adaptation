"""Run YOLOv5m on the published Garbage Object Detection validation images."""

import argparse
import csv
import os
from pathlib import Path
import shutil
from statistics import mean
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
import torch_musa
import torchvision
from torch import nn

MODEL_DIR = Path(__file__).resolve().parent
PROJECT = MODEL_DIR.parents[3]
sys.path[:0] = [str(MODEL_DIR / "inference/yolov5"), str(PROJECT / "detection")]
from evaluate import COCO_SCHEMA, POLICY, file_hash, read, write
from models.common import Bottleneck, C3, Concat, Conv, SPPF
from models.experimental import attempt_load
from models.yolo import Detect, DetectionModel
from utils.augmentations import letterbox
from utils.general import non_max_suppression, scale_boxes

MODEL = "keremberke/yolov5m-garbage"
MODEL_REVISION = "ebdca4f80c13540fdea1638417ebd3ec0949fcf7"
DATASET = "keremberke/garbage-object-detection"
DATASET_REVISION = "d8ad1490da2686d7af5c6a7f3d8844f0f9542b0f"
YOLOV5_REVISION = "915bbf294bb74c859f0b41f1c23bc395014ea679"
WEIGHTS = MODEL_DIR / "weights/best.pt"
SIZE = 640
CONFIDENCE = 0.001
NMS_IOU = 0.65
MAX_DETECTIONS = 300
WARMUP = 20


def load_detector(device):
    # The publisher serialized classes through the PyPI yolov5 namespace.
    checkpoint_types = [
        (DetectionModel, "yolov5.models.yolo.DetectionModel"),
        (Detect, "yolov5.models.yolo.Detect"),
        (Bottleneck, "yolov5.models.common.Bottleneck"),
        (C3, "yolov5.models.common.C3"),
        (Concat, "yolov5.models.common.Concat"),
        (Conv, "yolov5.models.common.Conv"),
        (SPPF, "yolov5.models.common.SPPF"),
        set,
        nn.BatchNorm2d, nn.Conv2d, nn.MaxPool2d, nn.ModuleList, nn.Sequential, nn.SiLU, nn.Upsample,
    ]
    with torch.serialization.safe_globals(checkpoint_types):
        model = attempt_load(WEIGHTS, device=torch.device("cpu"))
    return model.to(device)


def detect(model, device, images, image_dir, timings_file, category_ids):
    synchronize = torch.musa.synchronize if device.type == "musa" else torch.cpu.synchronize
    elapsed_times, predictions = [], []
    with torch.inference_mode(), timings_file.open("w", newline="") as stream:
        timings = csv.writer(stream)
        timings.writerow(["image_id", "file_name", "forward_seconds"])
        for index, image in enumerate(images):
            path = image_dir / image["file_name"]
            original = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            padded, ratio, padding = letterbox(original, (SIZE, SIZE), auto=False)
            rgb_chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
            inputs = torch.from_numpy(rgb_chw).unsqueeze(0).float().div_(255).to(device)
            if index == 0:
                for _ in range(WARMUP):
                    model(inputs)
            synchronize(device)
            started = perf_counter()
            raw, _ = model(inputs)
            synchronize(device)
            elapsed = perf_counter() - started
            elapsed_times.append(elapsed)
            timings.writerow([image["id"], image["file_name"], elapsed])

            boxes, = non_max_suppression(
                raw.cpu(), conf_thres=CONFIDENCE, iou_thres=NMS_IOU,
                multi_label=True, max_det=MAX_DETECTIONS,
            )
            scale_boxes(padded.shape[:2], boxes[:, :4], original.shape[:2], (ratio, padding))
            for x1, y1, x2, y2, score, label in boxes.tolist():
                if x2 > x1 and y2 > y1:
                    predictions.append(dict(
                        image_id=image["id"], category_id=category_ids[int(label)],
                        bbox=[x1, y1, x2 - x1, y2 - y1], score=score,
                    ))
            if (index + 1) % 500 == 0:
                print(f"{index + 1}/{len(images)} images", flush=True)
    return predictions, elapsed_times


def publish(output, annotation, truth, images, predictions):
    bundle = output / "standardized_detection"
    completed = [image["id"] for image in images]
    full = len(images) == len(truth["images"])
    if full:
        bundle.mkdir()
        shutil.copyfile(annotation, bundle / "annotations.json")
    else:
        image_ids = set(completed)
        subset = dict(truth, images=images, annotations=[
            box for box in truth["annotations"] if box["image_id"] in image_ids
        ])
        write(bundle / "annotations.json", subset)
    write(bundle / "predictions.json", predictions)
    write(bundle / "protocol.json", dict(
        schema=COCO_SCHEMA, scoring_ready=True, evaluation=POLICY, model=MODEL,
        dataset=dict(id=DATASET, revision=DATASET_REVISION, split="valid", scope="full" if full else "subset"),
        completed_image_ids=completed, prediction_count=len(predictions),
        artifact_sha256={
            name: file_hash(bundle / name) for name in ("annotations.json", "predictions.json")
        },
    ))
    write(output / "inference_output.json", dict(
        state="completed", task="detection", scoring_ready=True, bundles=[bundle.name],
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--limit", type=int, metavar="N")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    dataset = PROJECT / "dataset/garbage-object-detection/valid"
    annotation = dataset / "annotations.json"
    truth = read(annotation)
    images = sorted(truth["images"], key=lambda image: image["id"])[:args.limit]
    torch.set_float32_matmul_precision("highest")
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    cv2.setNumThreads(1)
    device = torch.device(args.device)
    model = load_detector(device)
    ids_by_name = {category["name"].casefold(): category["id"] for category in truth["categories"]}
    category_ids = {label: ids_by_name[name.casefold()] for label, name in model.names.items()}
    predictions, elapsed = detect(
        model, device, images, dataset / "images", output / "forward_timings.csv", category_ids,
    )
    write(output / "model_info.json", dict(
        repository=MODEL, revision=MODEL_REVISION, weight_sha256=file_hash(WEIGHTS),
        yolov5_version="v7.0", yolov5_revision=YOLOV5_REVISION,
        torch_version=torch.__version__, torchvision_version=torchvision.__version__, model_names=model.names,
        category_ids_by_label=category_ids, input_size=[SIZE, SIZE],
        nms=dict(device="cpu", class_aware=True, multi_label=True, confidence=CONFIDENCE,
                 iou=NMS_IOU, max_det=MAX_DETECTIONS),
    ))
    write(output / "run.json", dict(
        model=MODEL, dataset=DATASET, split="valid", device=str(device),
        gpu_name=torch.musa.get_device_name(device) if device.type == "musa" else None,
        musa_visible_devices=os.environ.get("MUSA_VISIBLE_DEVICES"),
        dtype="float32", tf32=False, batch_size=1, warmup=WARMUP, timed_images=len(images),
        average_forward_ms_per_image=1000 * mean(elapsed),
        timing_scope="Synchronized model forward and head decoding",
    ))
    publish(output, annotation, truth, images, predictions)
    print(f"{MODEL}: {len(images)} images, {len(predictions)} predictions on {device}", flush=True)


if __name__ == "__main__":
    main()
