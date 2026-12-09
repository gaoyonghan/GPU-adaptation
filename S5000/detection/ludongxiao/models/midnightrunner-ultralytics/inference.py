#!/usr/bin/env python3
"""Run MidnightRunner's YOLOv8n face detector on WIDER FACE val."""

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
MODEL_ID = "MidnightRunner/Ultralytics"
DATASET_ID = "wider_face_val"
WEIGHT = MODEL_DIR / "weights/face_yolov8n_v2.pt"
WEIGHT_REVISION = "b2121b71f6199e5ec9dc70ab534010b1019ccd7e"
INPUT_SIZE = (640, 640)
CONFIDENCE = 0.001
NMS_IOU = 0.7
MAX_DETECTIONS = 300
FACE_CATEGORY = {"id": 1, "name": "face"}


def start_s5000_environment():
    conda = Path.home() / "workspace/shared/miniconda3"
    base = conda / "envs/ludongxiao_musa"
    overlay = MODEL_DIR.parents[1] / "environment/.runtime/ultralytics-8.3.228-cpuvision"
    custom_python = os.environ.get("DETECTION_PYTHON")
    python = Path(custom_python).resolve() if custom_python else base / "bin/python3.10"
    env = os.environ.copy()
    libraries = [str(python.parent.parent / "lib"), str(conda / "lib"), "/usr/local/musa/lib"]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [*libraries, env.get("LD_LIBRARY_PATH")]))
    if not custom_python:
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(overlay), env.get("PYTHONPATH")]))
    env["MIDNIGHTRUNNER_ENV_READY"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    os.execve(python, [str(python), "-u", str(MODEL_DIR / "inference.py"), *sys.argv[1:]], env)


def publish(output, run, ground_truth, annotation_path):
    from evaluate import COCO_SCHEMA, POLICY, file_hash, write

    bundle = output / "standardized_detection"
    bundle.mkdir()
    if run["scope"] == "full":
        shutil.copyfile(annotation_path, bundle / "annotations.json")
    else:
        write(bundle / "annotations.json", ground_truth)
    shutil.copyfile(output / "predictions.json", bundle / "predictions.json")
    write(bundle / "protocol.json", {
        "schema": COCO_SCHEMA,
        "scoring_ready": True,
        "evaluation": POLICY,
        "model": MODEL_ID,
        "dataset": {
            "id": DATASET_ID, "scope": run["scope"], "category_ids": [FACE_CATEGORY["id"]],
            "ground_truth": "WIDER FACE val converted to COCO bbox",
            "ground_truth_source_sha256": run["annotations_sha256"],
        },
        "completed_image_ids": run["completed_image_ids"],
        "prediction_count": run["prediction_count"],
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
    output = (args.output_dir or MODEL_DIR / "result" / f"{DATASET_ID}_{stamp}").resolve()
    output.mkdir(parents=True)
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(output / ".ultralytics"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_OFFLINE", "true")

    import cv2
    import numpy as np
    import torch
    import torch_musa
    import torchvision  # Ultralytics NMS uses the installed CPU torchvision operator.
    from ultralytics import YOLO, __version__ as ultralytics_version
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import scale_boxes

    device = torch.device(args.device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    synchronize = torch.musa.synchronize if device.type == "musa" else torch.cpu.synchronize

    checkpoint = YOLO(WEIGHT)
    model = checkpoint.model.eval().float().fuse(verbose=False).to(device)
    letterbox = LetterBox(new_shape=INPUT_SIZE, auto=False, stride=32)
    dataset = args.dataset.resolve()
    annotation_path = dataset / "annotations.json"
    ground_truth = read(annotation_path)
    images = sorted(ground_truth["images"], key=lambda image: image["id"])
    selected = images[:args.limit]
    completed_ids = [image["id"] for image in selected]
    scope = "full" if len(selected) == len(images) else "subset"
    if scope == "subset":
        image_ids = set(completed_ids)
        ground_truth["images"] = selected
        ground_truth["annotations"] = [
            annotation for annotation in ground_truth["annotations"] if annotation["image_id"] in image_ids
        ]

    predictions = []
    forward_seconds = []
    with torch.inference_mode(), (output / "forward_timings.csv").open("w", newline="") as stream:
        timings = csv.writer(stream)
        timings.writerow(["image_id", "file_name", "forward_seconds"])
        for index, image in enumerate(selected, start=1):
            image_path = dataset / "images" / image["file_name"]
            original = cv2.imread(str(image_path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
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

            detections = non_max_suppression(
                raw.cpu(), conf_thres=CONFIDENCE, iou_thres=NMS_IOU, max_det=MAX_DETECTIONS,
            )[0]
            scale_boxes(INPUT_SIZE, detections[:, :4], original.shape[:2])
            for x1, y1, x2, y2, score, _ in detections.tolist():
                if x2 > x1 and y2 > y1:
                    predictions.append({
                        "image_id": image["id"], "category_id": FACE_CATEGORY["id"],
                        "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score,
                    })
            if index == 1 or index % 100 == 0 or index == len(selected):
                print(f"{MODEL_ID}: {index}/{len(selected)} images", flush=True)

    prediction_path = output / "predictions.json"
    write(prediction_path, predictions)
    write(output / "model_info.json", {
        "repository": MODEL_ID, "weight_source_path": f"bbox/{WEIGHT.name}",
        "weight_revision": WEIGHT_REVISION, "weight_sha256": file_hash(WEIGHT),
        "training_ultralytics_version": checkpoint.ckpt["version"],
        "inference_ultralytics_version": ultralytics_version,
        "torch_version": torch.__version__, "torchvision_version": torchvision.__version__,
        "input_size": list(INPUT_SIZE), "confidence_threshold": CONFIDENCE,
        "nms_iou_threshold": NMS_IOU, "max_detections": MAX_DETECTIONS,
        "category_mapping": [{"model_id": 0, "model_name": checkpoint.names[0], "category_id": FACE_CATEGORY["id"]}],
    })
    run = {
        "schema": "coco-bbox-inference/v1", "model": MODEL_ID, "dataset": DATASET_ID,
        "scope": scope, "device": str(device),
        "gpu_name": torch.musa.get_device_name(device) if device.type == "musa" else None,
        "musa_visible_devices": os.environ.get("MUSA_VISIBLE_DEVICES"),
        "command": [sys.executable, *sys.argv], "dataset_directory": str(dataset),
        "annotations_sha256": file_hash(annotation_path), "predictions_sha256": file_hash(prediction_path),
        "categories": [FACE_CATEGORY], "completed_image_ids": completed_ids,
        "prediction_count": len(predictions),
        "timing": {
            "warmup_iterations": args.warmup, "actual_timed_images": len(forward_seconds),
            "total_forward_seconds": sum(forward_seconds),
            "average_forward_ms_per_image": 1000 * mean(forward_seconds),
            "scope": "Synchronized model forward and head decoding; excludes preprocessing, transfers, NMS and scoring",
        },
        "math_settings": {"dtype": "float32", "batch_size": 1, "tf32": False},
    }
    write(output / "run.json", run)
    publish(output, run, ground_truth, annotation_path)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PROJECT_DIR / "dataset/wider_face/val")
    parser.add_argument("--output-dir", type=Path, help="Path to a new run directory")
    parser.add_argument("--device", default="musa:0", help="MUSA device or cpu for comparison")
    parser.add_argument("--limit", type=int, help="Process the first N images for a smoke run")
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    if not os.environ.get("MIDNIGHTRUNNER_ENV_READY"):
        start_s5000_environment()
    sys.path.insert(0, str(PROJECT_DIR / "detection"))
    run_inference(args)


if __name__ == "__main__":
    main()
