"""Run one official Ultralytics COCO detector on S5000."""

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

from prepare_coco import DATASET, VIEW


IMAGE_SIZE = 640
CONFIDENCE = 0.001
NMS_IOU = 0.7
MAX_DETECTIONS = 300
WARMUP = 20


def load_detector(model_dir, device):
    source = json.loads((model_dir / "weights/source.json").read_bytes())
    checkpoint = YOLO(model_dir / "weights" / source["weight"])
    model = checkpoint.model.float().eval().fuse(verbose=False).to(device)
    assert checkpoint.task == "detect" and bool(model.end2end) == source["end2end"]
    return model, source


def make_dataset(model):
    config = get_cfg(overrides=dict(imgsz=IMAGE_SIZE, rect=True, cache=False, task="detect"))
    data = dict(names=model.names, nc=len(model.names), channels=3)
    return build_yolo_dataset(config, str(VIEW / "val2017.txt"), batch=1, data=data,
                              mode="val", rect=True, stride=int(model.stride.max()))


def predict(raw, sample, image_id, category_ids, end2end):
    detections, = non_max_suppression(
        raw.cpu(), conf_thres=CONFIDENCE, iou_thres=NMS_IOU, multi_label=True,
        max_det=MAX_DETECTIONS, end2end=end2end,
    )
    scale_boxes(sample["img"].shape[-2:], detections[:, :4], sample["ori_shape"], ratio_pad=sample["ratio_pad"])
    return [
        dict(image_id=image_id, category_id=category_ids[int(label)], score=score,
             bbox=[left, top, right - left, bottom - top])
        for left, top, right, bottom, score, label in detections.tolist()
        if right > left and bottom > top
    ]


def run(args):
    truth = json.loads((DATASET / "annotations/instances_val2017.json").read_bytes())
    images = {item["file_name"]: item for item in truth["images"]}
    device = torch.device("musa:0")
    torch.set_float32_matmul_precision("highest")
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    cv2.setNumThreads(1)
    model, source = load_detector(args.model, device)
    coco_ids = {row["name"]: row["id"] for row in truth["categories"]}
    category_ids = {label: coco_ids[name] for label, name in model.names.items()}
    dataset = make_dataset(model)
    assert len(dataset) == len(images) == 5000 and len(category_ids) == 80
    physical = os.environ.get("MUSA_VISIBLE_DEVICES", "0")
    selected = range(len(dataset))[:args.limit]
    args.output.mkdir()
    info = dict(
        **source, ultralytics=ultralytics_version, torch=torch.__version__,
        device=torch.musa.get_device_name(device), physical_device=physical,
        dtype="float32", tf32=False, batch_size=1, warmup=WARMUP, category_ids=category_ids,
        preprocessing="Ultralytics rectangular validation letterbox with native stride alignment",
        configured_image_size=IMAGE_SIZE, confidence=CONFIDENCE, max_detections=MAX_DETECTIONS,
        native_head=type(model.model[-1]).__name__, nms_iou=None if source["end2end"] else NMS_IOU,
    )
    (args.output / "model_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    with (
        torch.inference_mode(),
        (args.output / "forward_timings.csv").open("w", newline="", encoding="utf-8") as timing_stream,
        (args.output / "predictions.jsonl").open("w", encoding="utf-8") as output_stream,
    ):
        timings = csv.writer(timing_stream)
        timings.writerow(["image_id", "file_name", "input_height", "input_width", "forward_seconds", "physical_device"])
        for index in selected:
            sample = dataset[index]
            name = Path(sample["im_file"]).name
            image = images[name]
            pixels = sample["img"].unsqueeze(0).to(device, dtype=torch.float32).div_(255)
            if index == 0:
                for _ in range(WARMUP):
                    model(pixels)
            torch.musa.synchronize(device)
            start = perf_counter()
            raw, _ = model(pixels)
            torch.musa.synchronize(device)
            elapsed = perf_counter() - start
            height, width = pixels.shape[-2:]

            timings.writerow([image["id"], name, height, width, elapsed, physical])
            batch = predict(raw, sample, image["id"], category_ids, source["end2end"])
            output_stream.write(json.dumps(batch, separators=(",", ":"), allow_nan=False) + "\n")
            if index == 0 or (index + 1) % 250 == 0 or index + 1 == len(selected):
                print(f"MUSA device {physical}: {index + 1}/{len(selected)} images", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    run(parser.parse_args())
