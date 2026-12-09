"""Measure YOLOv13n with the upstream fork on COCO val2017."""

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch
import torch_musa
from ultralytics import YOLO, __version__ as ultralytics_version
from ultralytics.data.augment import LetterBox
from ultralytics.utils.ops import non_max_suppression, scale_boxes


ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parents[3] / "dataset/coco2017"
WARMUP = 20


def load_model(device):
    source = json.loads((ROOT / "weights/source.json").read_bytes())
    network = YOLO(ROOT / "weights" / source["weight"]).model.float().eval().fuse(verbose=False)
    return network.to(device), source


def run(output, limit):
    truth = json.loads((DATASET / "annotations/instances_val2017.json").read_bytes())
    images = sorted(truth["images"], key=lambda row: row["id"])[:limit]
    device = torch.device("musa:0")
    torch.set_float32_matmul_precision("highest")
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False
    cv2.setNumThreads(1)
    model, source = load_model(device)
    by_name = {row["name"]: row["id"] for row in truth["categories"]}
    categories = {label: by_name[name] for label, name in model.names.items()}
    transform = LetterBox(new_shape=(640, 640), auto=True, stride=int(model.stride.max()))
    physical = os.environ.get("MUSA_VISIBLE_DEVICES", "0")
    output.mkdir()
    info = dict(**source, ultralytics=ultralytics_version, torch=torch.__version__,
                warmup=WARMUP, physical_device=physical, device=torch.musa.get_device_name(device),
                batch_size=1, dtype="float32", category_ids=categories)
    (output / "model_info.json").write_text(json.dumps(info, indent=2) + "\n")

    with (
        torch.inference_mode(),
        (output / "forward_timings.csv").open("w", newline="") as elapsed,
        (output / "predictions.jsonl").open("w") as predictions,
    ):
        writer = csv.writer(elapsed)
        writer.writerow(["image_id", "file_name", "input_height", "input_width", "forward_seconds", "physical_device"])
        for index, image in enumerate(images, 1):
            with Image.open(DATASET / "val2017" / image["file_name"]) as opened:
                rgb = np.asarray(opened.convert("RGB"))
            padded = transform(image=rgb)
            tensor = torch.from_numpy(np.ascontiguousarray(padded.transpose(2, 0, 1)))
            tensor = tensor.unsqueeze(0).to(device, dtype=torch.float32).div_(255)
            if index == 1:
                for _ in range(WARMUP):
                    model(tensor)
            torch.musa.synchronize(device)
            start = perf_counter()
            raw, _ = model(tensor)
            torch.musa.synchronize(device)
            seconds = perf_counter() - start
            height, width = tensor.shape[-2:]
            writer.writerow([image["id"], image["file_name"], height, width, seconds, physical])
            boxes, = non_max_suppression(raw.cpu(), conf_thres=0.001, iou_thres=0.7, max_det=300)
            scale_boxes(padded.shape[:2], boxes[:, :4], rgb.shape[:2])
            batch = [
                dict(image_id=image["id"], category_id=categories[int(label)], score=score,
                     bbox=[left, top, right - left, bottom - top])
                for left, top, right, bottom, score, label in boxes.tolist()
                if right > left and bottom > top
            ]
            predictions.write(json.dumps(batch, separators=(",", ":"), allow_nan=False) + "\n")
            if index == 1 or index % 250 == 0 or index == len(images):
                print(f"MUSA {physical}: {index}/{len(images)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run(args.output, args.limit)
