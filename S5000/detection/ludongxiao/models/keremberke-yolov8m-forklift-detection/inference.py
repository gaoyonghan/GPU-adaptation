#!/usr/bin/env python3
"""Run the official YOLOv8m forklift checkpoint on its full validation split."""

import argparse
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
from statistics import mean
import sys
from time import perf_counter


MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parents[3]
MODEL_ID = "keremberke/yolov8m-forklift-detection"
MODEL_REVISION = "6ec7a4f19deca016c4f6f5d87b8e90b98b5ec415"
DATASET_ID = "keremberke/forklift-object-detection"
DATASET_REVISION = "2c0f4e8e9085f3079b80137e780aab0e54936cfc"
WEIGHTS = MODEL_DIR / "weights/best.pt"
SIDE = 640
CONFIDENCE = 0.001
NMS_IOU = 0.7
MAX_DETECTIONS = 300


def start_s5000_environment():
    conda = Path.home() / "workspace/shared/miniconda3"
    base = conda / "envs/ludongxiao_musa"
    overlay = MODEL_DIR.parents[1] / "environment/.runtime/ultralytics-8.0.21"
    custom = os.environ.get("DETECTION_PYTHON")
    python = Path(custom).resolve() if custom else base / "bin/python3.10"
    env = os.environ.copy()
    libraries = [str(python.parent.parent / "lib"), str(conda / "lib"), "/usr/local/musa/lib"]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [*libraries, env.get("LD_LIBRARY_PATH")]))
    if not custom:
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(overlay), env.get("PYTHONPATH")]))
    env["FORKLIFT_ENV_READY"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    os.execve(python, [str(python), "-u", str(MODEL_DIR / "inference.py"), *sys.argv[1:]], env)


def load_detector(device):
    import torch
    from torch import nn
    from ultralytics.nn.modules import Bottleneck, C2f, Concat, Conv, Detect, DFL, SPPF
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.yolo.utils import IterableSimpleNamespace

    checkpoint_types = [
        Bottleneck, C2f, Concat, Conv, Detect, DFL, SPPF, DetectionModel, IterableSimpleNamespace,
        nn.BatchNorm2d, nn.Conv2d, nn.MaxPool2d, nn.ModuleList, nn.Sequential, nn.SiLU, nn.Upsample,
    ]
    with torch.serialization.safe_globals(checkpoint_types):
        checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model = (checkpoint.get("ema") or checkpoint["model"]).float().eval().fuse().to(device)
    return model, checkpoint["version"]


def publish(output, run, ground_truth, annotation_path):
    from evaluate import COCO_SCHEMA, POLICY, file_hash, write

    bundle = output / "standardized_detection"
    bundle.mkdir()
    if run["scope"] == "full":
        shutil.copyfile(annotation_path, bundle / "annotations.json")
    else:
        image_ids = set(run["completed_image_ids"])
        subset = dict(ground_truth)
        subset["images"] = [image for image in ground_truth["images"] if image["id"] in image_ids]
        subset["annotations"] = [
            row for row in ground_truth["annotations"] if row["image_id"] in image_ids
        ]
        write(bundle / "annotations.json", subset)
    shutil.copyfile(output / "predictions.json", bundle / "predictions.json")
    write(bundle / "protocol.json", {
        "schema": COCO_SCHEMA, "scoring_ready": True, "evaluation": POLICY, "model": MODEL_ID,
        "dataset": {
            "id": DATASET_ID, "revision": DATASET_REVISION, "split": "valid", "scope": run["scope"],
            "category_ids": [category["id"] for category in ground_truth["categories"]],
            "ground_truth_source_sha256": run["annotations_sha256"],
        },
        "completed_image_ids": run["completed_image_ids"], "prediction_count": run["prediction_count"],
        "artifact_sha256": {
            "annotations.json": file_hash(bundle / "annotations.json"),
            "predictions.json": run["predictions_sha256"],
        },
    })
    write(output / "inference_output.json", {
        "state": "completed", "task": "detection", "scoring_ready": True, "bundles": [bundle.name],
    })


def run_inference(args):
    from evaluate import file_hash, read, write

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = (args.output_dir or MODEL_DIR / "result" / f"forklift_valid_{stamp}").resolve()
    output.mkdir(parents=True)
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ["YOLO_CONFIG_DIR"] = str(output / ".ultralytics")
    write(output / ".ultralytics/settings.yaml", {
        "datasets_dir": str(PROJECT_DIR / "dataset"), "weights_dir": str(WEIGHTS.parent),
        "runs_dir": str(output), "sync": False, "uuid": 0, "settings_version": "0.0.1",
    })

    import cv2
    import numpy as np
    import torch
    import torch_musa
    import torchvision
    from ultralytics import __version__
    from ultralytics.yolo.data.augment import LetterBox
    from ultralytics.yolo.utils.ops import non_max_suppression, scale_boxes

    device = torch.device(args.device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    synchronize = torch.musa.synchronize if device.type == "musa" else torch.cpu.synchronize
    model, training_version = load_detector(device)
    letterbox = LetterBox(new_shape=(SIDE, SIDE), auto=False, stride=32)

    dataset = args.dataset.resolve()
    annotation_path = dataset / "annotations.json"
    ground_truth = read(annotation_path)
    images = sorted(ground_truth["images"], key=lambda image: image["id"])
    selected = images[:args.limit]
    ids_by_name = {category["name"]: category["id"] for category in ground_truth["categories"]}
    category_ids = {label: ids_by_name[name] for label, name in model.names.items()}

    predictions = []
    forward_seconds = []
    with torch.inference_mode(), (output / "forward_timings.csv").open("w", newline="") as stream:
        timings = csv.writer(stream)
        timings.writerow(["image_id", "file_name", "forward_seconds"])
        for index, image in enumerate(selected, start=1):
            path = dataset / "images" / image["file_name"]
            original = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            padded = letterbox(image=original)
            rgb_chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
            tensor = torch.from_numpy(rgb_chw).unsqueeze(0).float().div_(255).to(device)
            if index == 1:
                for _ in range(args.warmup):
                    model(tensor)
            synchronize(device)
            started = perf_counter()
            raw, _ = model(tensor)
            synchronize(device)
            elapsed = perf_counter() - started
            timings.writerow([image["id"], image["file_name"], elapsed])
            forward_seconds.append(elapsed)

            detections, = non_max_suppression(
                raw.cpu(), conf_thres=CONFIDENCE, iou_thres=NMS_IOU, multi_label=True, max_det=MAX_DETECTIONS,
            )
            height, width = original.shape[:2]
            gain = SIDE / max(height, width)
            padding = ((SIDE - round(width * gain)) // 2, (SIDE - round(height * gain)) // 2)
            scale_boxes(
                (SIDE, SIDE), detections[:, :4], (height, width), ratio_pad=((gain, gain), padding),
            )
            for x1, y1, x2, y2, score, label in detections.tolist():
                if x2 > x1 and y2 > y1:
                    predictions.append({
                        "image_id": image["id"], "category_id": category_ids[int(label)],
                        "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score,
                    })
            if index == 1 or index % 100 == 0 or index == len(selected):
                print(f"{MODEL_ID}: {index}/{len(selected)} images", flush=True)

    prediction_path = output / "predictions.json"
    write(prediction_path, predictions)
    write(output / "model_info.json", {
        "repository": MODEL_ID, "weight_revision": MODEL_REVISION, "weight_source_path": "best.pt",
        "weight_sha256": file_hash(WEIGHTS), "training_ultralytics_version": training_version,
        "inference_ultralytics_version": __version__, "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__, "input_size": [SIDE, SIDE],
        "model_names": model.names, "category_ids_by_label": category_ids,
        "nms": {"device": "cpu", "class_aware": True, "multi_label": True,
                "confidence": CONFIDENCE, "iou": NMS_IOU, "max_det": MAX_DETECTIONS},
    })
    run = {
        "schema": "coco-bbox-inference/v1", "model": MODEL_ID, "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION, "split": "valid",
        "scope": "full" if len(selected) == len(images) else "subset", "device": str(device),
        "gpu_name": torch.musa.get_device_name(device) if device.type == "musa" else None,
        "musa_visible_devices": os.environ.get("MUSA_VISIBLE_DEVICES"), "command": [sys.executable, *sys.argv],
        "dataset_directory": str(dataset), "annotations_sha256": file_hash(annotation_path),
        "predictions_sha256": file_hash(prediction_path), "categories": ground_truth["categories"],
        "completed_image_ids": [image["id"] for image in selected], "prediction_count": len(predictions),
        "timing": {
            "warmup_iterations": args.warmup, "actual_timed_images": len(forward_seconds),
            "total_forward_seconds": sum(forward_seconds), "average_forward_ms_per_image": 1000 * mean(forward_seconds),
            "scope": "Synchronized forward including head decoding; excludes preprocessing, transfers, NMS and scoring",
        },
        "math_settings": {"dtype": "float32", "batch_size": 1, "tf32": False},
    }
    write(output / "run.json", run)
    publish(output, run, ground_truth, annotation_path)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PROJECT_DIR / "dataset/forklift-object-detection/valid")
    parser.add_argument("--output-dir", type=Path, help="Path to a new run directory")
    parser.add_argument("--device", default="musa:0", help="MUSA device or cpu for comparison")
    parser.add_argument("--limit", type=int, help="Process the first N images for a smoke run")
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    if not os.environ.get("FORKLIFT_ENV_READY"):
        start_s5000_environment()
    sys.path.insert(0, str(PROJECT_DIR / "detection"))
    run_inference(args)


if __name__ == "__main__":
    main()
