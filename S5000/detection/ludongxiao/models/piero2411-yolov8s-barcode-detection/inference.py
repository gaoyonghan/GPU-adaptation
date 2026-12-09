"""Evaluate the published Piero2411 YOLOv8s checkpoint on S5000."""

import argparse
import csv
import os
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch
import torch_musa
from ultralytics import YOLO, __version__
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes


MODEL = Path(__file__).resolve().parent
PROJECT = MODEL.parents[3]
sys.path.insert(0, str(PROJECT / "detection"))
from evaluate import COCO_SCHEMA, POLICY, file_hash, read, write


DATASET_ID = "Dynamsoft-barcode-qrcode-external-test"
DATA = PROJECT / "dataset" / (DATASET_ID + "-synthetic")
DEVICE = torch.device("musa:0")
ANNOTATIONS = DATA / "annotations" / "instances_test.json"
ANNOTATION_SHA256 = "0eee0564b42b1c5ef72443063edd4ddbbcccf48e4fbf3d1227a4cc996229c849"
IMAGE_SIZE = 640
WARMUP = 5
CONFIDENCE = 0.001
NMS_IOU = 0.70
MAX_DETECTIONS = 300


def infer(model, images):
    letterbox = LetterBox(new_shape=(IMAGE_SIZE, IMAGE_SIZE), auto=True, stride=int(model.stride.max()))
    physical = os.environ["MUSA_VISIBLE_DEVICES"]
    timings, predictions = [], []
    for index, image in enumerate(images, start=1):
        with Image.open(DATA / image["file_name"]) as original:
            rgb = np.asarray(original.convert("RGB"))
        assert rgb.shape[:2] == (image["height"], image["width"])
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        padded = letterbox(image=bgr)
        chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
        pixels = torch.from_numpy(chw).unsqueeze(0).to(DEVICE, dtype=torch.float32).div_(255)
        if index == 1:
            for _ in range(WARMUP):
                model(pixels)
        torch.musa.synchronize(DEVICE)
        start = perf_counter()
        raw, _ = model(pixels)
        torch.musa.synchronize(DEVICE)
        seconds = perf_counter() - start
        timings.append((image["id"], image["file_name"], seconds, physical))

        boxes, = non_max_suppression(
            raw.cpu(), conf_thres=CONFIDENCE, iou_thres=NMS_IOU,
            multi_label=False, max_det=MAX_DETECTIONS,
        )
        scale_boxes(pixels.shape[-2:], boxes[:, :4], rgb.shape[:2])
        predictions.extend(
            dict(image_id=image["id"], category_id=int(label), score=score,
                 bbox=[left, top, right - left, bottom - top])
            for left, top, right, bottom, score, label in boxes.tolist()
            if right > left and bottom > top
        )
        if index == 1 or index % 100 == 0 or index == len(images):
            print(f"MUSA {physical}: {index}/{len(images)}", flush=True)
    return timings, predictions


def publish(run, truth, timings, predictions, source, limit):
    bundle = run / "standardized_detection"
    bundle.mkdir()
    write(bundle / "annotations.json", truth)
    write(bundle / "predictions.json", predictions)
    with (run / "forward_timings.csv").open("w", newline="", encoding="utf-8") as stream:
        out = csv.writer(stream)
        out.writerow(["image_id", "file_name", "forward_seconds", "physical_device"])
        out.writerows(timings)

    dataset = dict(id=DATASET_ID, name="Dynamsoft Verified Collection", split="test",
                   scope="smoke" if limit else "full", subset="synthetic-images",
                   revision=truth["info"]["source_revision"],
                   annotation_source="annotations/instances_test.json",
                   source_annotation_sha256=ANNOTATION_SHA256)
    labels = {category["id"]: category["name"] for category in truth["categories"]}
    data = dict(**dataset, images=len(truth["images"]), annotations=len(truth["annotations"]),
                classes={name: sum(row["category_id"] == key for row in truth["annotations"])
                         for key, name in labels.items()})
    completed = [row[0] for row in timings]
    assert completed == [image["id"] for image in truth["images"]]
    write(bundle / "protocol.json", dict(
        schema=COCO_SCHEMA, scoring_ready=True, model=source["model"], dataset=dataset, evaluation=POLICY,
        completed_image_ids=completed, prediction_count=len(predictions),
        artifact_sha256={name: file_hash(bundle / name) for name in ("annotations.json", "predictions.json")},
    ))
    write(run / "dataset_info.json", data)
    write(run / "model_info.json", dict(
        **source, ultralytics=__version__, torch=torch.__version__,
        image_size=IMAGE_SIZE, confidence=CONFIDENCE, nms_iou=NMS_IOU, max_detections=MAX_DETECTIONS,
        rectangular_input=True, multi_label_nms=False,
    ))
    write(run / "run.json", dict(
        model=source["model"], dataset=dataset, physical_device=os.environ["MUSA_VISIBLE_DEVICES"],
        device=torch.musa.get_device_name(DEVICE), dtype="float32", batch_size=1, warmup=WARMUP,
        timed_images=len(timings), prediction_count=len(predictions),
        average_forward_ms_per_image=mean(1000 * row[2] for row in timings),
    ))
    write(run / "inference_output.json", dict(
        state="completed", task="detection", scoring_ready=True, bundles=[bundle.name],
    ))


def validate(run, limit):
    assert file_hash(ANNOTATIONS) == ANNOTATION_SHA256
    truth = read(ANNOTATIONS)
    images = truth["images"][:limit]
    selected = {image["id"] for image in images}
    truth["images"] = images
    truth["annotations"] = [row for row in truth["annotations"] if row["image_id"] in selected]
    source = read(MODEL / "weights/source.json")
    torch.musa.set_device(DEVICE)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    cv2.setNumThreads(1)
    checkpoint = YOLO(MODEL / "weights" / source["weight"])
    assert checkpoint.task == "detect" and checkpoint.names == {0: "barcode", 1: "qrcode"}
    model = checkpoint.model.float().eval().fuse(verbose=False).to(DEVICE)
    with torch.inference_mode():
        timings, predictions = infer(model, images)
    publish(run, truth, timings, predictions, source, limit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    validate(args.run.resolve(), args.limit)
