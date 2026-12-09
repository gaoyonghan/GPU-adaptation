"""Evaluate the original YOLOv10 end-to-end checkpoint on ISFire-4 test."""

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import torch
import torch_musa
from ultralytics import YOLO, __version__ as ultralytics_version
from ultralytics.cfg import get_cfg
from ultralytics.data import build_yolo_dataset
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes


MODEL_DIR = Path(__file__).resolve().parent
WEIGHTS = MODEL_DIR / "weights/best.pt"
DATASET = MODEL_DIR.parents[3] / "dataset/isfire-4"
MODEL = "TommyNgx/YOLOv10-Fire-and-Smoke-Detection"
MODEL_REVISION = "c4f0f354b2f37d8c8c3f2b0647045feca4e756af"
SPACE_REVISION = "d49072e58d2ca32f22f9e033aa68278bc7119a77"
WEIGHT_SHA = "5f4bf49497480dcb78baeeefbf12119e4b45344d5644aa2bbed1a20017e14ca8"
IMAGE_SIZE = 640
CONFIDENCE = 0.001
MAX_DETECTIONS = 300
WARMUP = 20


def load_detector(device):
    checkpoint = YOLO(WEIGHTS)
    network = checkpoint.model.eval().fuse(verbose=False).to(device)
    return network, checkpoint.ckpt["version"]


def make_dataset(network):
    config = get_cfg(overrides=dict(imgsz=IMAGE_SIZE, rect=True, cache=False, task="detect"))
    data = dict(names=network.names, nc=len(network.names), channels=3)
    return build_yolo_dataset(config, str(DATASET / "images/test"), batch=1, data=data,
                              mode="val", rect=True, stride=int(network.stride.max()))


def predict(raw, sample, image_id, category_ids):
    predictions, = non_max_suppression(
        raw.cpu(), conf_thres=CONFIDENCE, max_det=MAX_DETECTIONS, end2end=True,
    )
    scale_boxes(sample["img"].shape[-2:], predictions[:, :4], sample["ori_shape"], ratio_pad=sample["ratio_pad"])
    return [
        dict(image_id=image_id, category_id=category_ids[int(label)], score=score,
             bbox=[left, top, right - left, bottom - top])
        for left, top, right, bottom, score, label in predictions.tolist()
        if right > left and bottom > top
    ]


def run(args):
    truth = json.loads(args.annotations.read_bytes())
    images = {Path(row["file_name"]).name: row for row in truth["images"]}
    device = torch.device("musa:0")
    torch.set_float32_matmul_precision("highest")
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    cv2.setNumThreads(1)
    network, training_version = load_detector(device)
    assert network.end2end and type(network.model[-1]).__name__ == "v10Detect"
    coco_ids = {row["name"].casefold(): row["id"] for row in truth["categories"]}
    category_ids = {index: coco_ids[name.casefold()] for index, name in network.names.items()}
    dataset = make_dataset(network)
    assert len(dataset) == len(images) and sum(len(label["cls"]) for label in dataset.labels) == len(truth["annotations"])
    physical_device = os.environ.get("MUSA_VISIBLE_DEVICES", "0")
    selected = range(len(dataset))[:args.limit]

    args.output.mkdir()
    info = dict(
        model=MODEL, revision=MODEL_REVISION, space_revision=SPACE_REVISION, weight_sha256=WEIGHT_SHA,
        training_ultralytics=training_version, inference_ultralytics=ultralytics_version,
        torch=torch.__version__, device=torch.musa.get_device_name(device), physical_device=physical_device,
        category_mapping=category_ids, batch_size=1, warmup=args.warmup, dtype="float32", tf32=False,
        requested_image_size=IMAGE_SIZE, rectangular_validation=True,
        confidence=CONFIDENCE, max_detections=MAX_DETECTIONS, end2end=True, nms=None,
    )
    (args.output / "model_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    with (
        torch.inference_mode(),
        (args.output / "forward_timings.csv").open("w", newline="", encoding="utf-8") as timing_stream,
        (args.output / "predictions.jsonl").open("w", encoding="utf-8") as prediction_stream,
    ):
        timings = csv.writer(timing_stream)
        timings.writerow(["image_id", "file_name", "input_height", "input_width", "forward_seconds", "physical_device"])
        for index in selected:
            sample = dataset[index]
            name = Path(sample["im_file"]).name
            image = images[name]
            pixels = sample["img"].unsqueeze(0).to(device, dtype=torch.float32).div_(255)
            if index == 0:
                for _ in range(args.warmup):
                    network(pixels)
            torch.musa.synchronize(device)
            start = perf_counter()
            raw, _ = network(pixels)
            torch.musa.synchronize(device)
            elapsed = perf_counter() - start

            height, width = pixels.shape[-2:]
            timings.writerow([image["id"], name, height, width, elapsed, physical_device])
            batch = predict(raw, sample, image["id"], category_ids)
            prediction_stream.write(json.dumps(batch, separators=(",", ":"), allow_nan=False) + "\n")
            if index == 0 or (index + 1) % 100 == 0 or index + 1 == len(selected):
                print(f"MUSA device {physical_device}: {index + 1}/{len(selected)} images", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, default=DATASET / "annotations.json")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    run(parser.parse_args())
