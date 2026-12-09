#!/usr/bin/env python3
"""Run the published YOLOv10s FP32 ONNX on COCO 2017 val."""

import argparse
import csv
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from math import floor
import os
from pathlib import Path
import shutil
from statistics import mean
import sys
from time import perf_counter


MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parents[3]
MODEL_ID = "onnx-community/yolov10s"
MODEL_REVISION = "7485ebdc9f6c8ffe6396a5b1ae02c09ac173be0c"
DATASET_ID = "coco2017_val"
WEIGHTS = MODEL_DIR / "weights/model.onnx"


def start_s5000_environment():
    conda = Path.home() / "workspace/shared/miniconda3"
    base = conda / "envs/ludongxiao_musa"
    overlay = MODEL_DIR.parents[1] / "environment/.runtime/onnx-1.18.0-ort-1.22.1-cpuvision"
    custom_python = os.environ.get("DETECTION_PYTHON")
    python = Path(custom_python).resolve() if custom_python else base / "bin/python3.10"
    env = os.environ.copy()
    libraries = [str(python.parent.parent / "lib"), str(conda / "lib"), "/usr/local/musa/lib"]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [*libraries, env.get("LD_LIBRARY_PATH")]))
    if not custom_python:
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(overlay), env.get("PYTHONPATH")]))
    env["YOLOV10S_ENV_READY"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    os.execve(python, [str(python), "-u", str(MODEL_DIR / "inference.py"), *sys.argv[1:]], env)


def resize_dimension(value):
    # Transformers.js uses Math.floor(Number(value.toFixed(2))).
    return floor(Decimal.from_float(value).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))


def prepare_image(path, processor):
    import numpy as np
    from PIL import Image
    import torch

    side = processor["pad_size"]
    with Image.open(path) as image:
        width, height = image.size
        scale = processor["size"]["longest_edge"] / max(width, height)
        resized_width = resize_dimension(width * scale)
        resized_height = resize_dimension(height * scale)
        resized = image.convert("RGB").resize((resized_width, resized_height), processor["resample"])
        pixels = np.asarray(resized, dtype=np.float64) * processor["rescale_factor"]
    padded = np.zeros((side, side, 3), dtype=np.float32)
    padded[:resized_height, :resized_width] = pixels
    tensor = torch.from_numpy(np.ascontiguousarray(padded.transpose(2, 0, 1)[None]))
    return tensor, (width / resized_width, height / resized_height)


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
            annotation for annotation in ground_truth["annotations"] if annotation["image_id"] in image_ids
        ]
        write(bundle / "annotations.json", subset)
    shutil.copyfile(output / "predictions.json", bundle / "predictions.json")
    write(bundle / "protocol.json", {
        "schema": COCO_SCHEMA, "scoring_ready": True, "evaluation": POLICY, "model": MODEL_ID,
        "dataset": {
            "id": DATASET_ID, "scope": run["scope"], "ground_truth": "official COCO 2017 val",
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
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    import onnx
    import torch
    import torch_musa
    from evaluate import file_hash, read, write
    from graph_runtime import YOLOv10Graph

    device = torch.device(args.device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    synchronize = torch.musa.synchronize if device.type == "musa" else torch.cpu.synchronize
    model = YOLOv10Graph(WEIGHTS).eval().to(device)

    dataset = args.dataset.resolve()
    annotation_path = dataset / "annotations/instances_val2017.json"
    ground_truth = read(annotation_path)
    images = sorted(ground_truth["images"], key=lambda image: image["id"])
    selected = images[:args.limit]
    publisher_labels = read(WEIGHTS.with_name("config.json"))["id2label"]
    processor = read(WEIGHTS.with_name("preprocessor_config.json"))
    coco_ids = {row["name"]: row["id"] for row in ground_truth["categories"]}
    category_ids = {int(index): coco_ids[name] for index, name in publisher_labels.items()}

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = (args.output_dir or MODEL_DIR / "result" / f"{DATASET_ID}_{stamp}").resolve()
    output.mkdir(parents=True)
    predictions = []
    forward_seconds = []
    with torch.inference_mode(), (output / "forward_timings.csv").open("w", newline="") as stream:
        timings = csv.writer(stream)
        timings.writerow(["image_id", "file_name", "forward_seconds"])
        for index, image in enumerate(selected, start=1):
            tensor, (scale_x, scale_y) = prepare_image(dataset / "val2017" / image["file_name"], processor)
            tensor = tensor.to(device)
            if index == 1:
                for _ in range(args.warmup):
                    model(tensor)
            synchronize(device)
            started = perf_counter()
            raw = model(tensor)
            synchronize(device)
            elapsed = perf_counter() - started
            timings.writerow([image["id"], image["file_name"], elapsed])
            forward_seconds.append(elapsed)

            for x1, y1, x2, y2, score, label in raw[0].cpu().tolist():
                if score > 0 and x2 > x1 and y2 > y1:
                    left, top = x1 * scale_x, y1 * scale_y
                    right, bottom = x2 * scale_x, y2 * scale_y
                    predictions.append({
                        "image_id": image["id"], "category_id": category_ids[int(label)],
                        "bbox": [left, top, right - left, bottom - top], "score": score,
                    })
            if index == 1 or index % 100 == 0 or index == len(selected):
                print(f"{MODEL_ID}: {index}/{len(selected)} images", flush=True)

    prediction_path = output / "predictions.json"
    write(prediction_path, predictions)
    write(output / "model_info.json", {
        "repository": MODEL_ID, "weight_revision": MODEL_REVISION, "weight_source_path": "onnx/model.onnx",
        "weight_sha256": file_hash(WEIGHTS), "onnx_version": onnx.__version__, "torch_version": torch.__version__,
        "backend": "Original ONNX graph with PyTorch device tensors", "graph": model.summary,
        "processor": processor, "input_shape": [1, 3, 640, 640], "output_shape": [1, 300, 6],
        "output_columns": ["xmin", "ymin", "xmax", "ymax", "score", "label_index"],
        "score_threshold": 0.0, "topk": "Stable descending sort with the original lower-index tie order",
        "nms": False, "model_names": publisher_labels, "category_ids_by_label": category_ids,
    })
    run = {
        "schema": "coco-bbox-inference/v1", "model": MODEL_ID, "dataset": DATASET_ID,
        "scope": "full" if len(selected) == len(images) else "subset", "device": str(device),
        "gpu_name": torch.musa.get_device_name(device) if device.type == "musa" else None,
        "musa_visible_devices": os.environ.get("MUSA_VISIBLE_DEVICES"), "command": [sys.executable, *sys.argv],
        "dataset_directory": str(dataset), "annotations_sha256": file_hash(annotation_path),
        "predictions_sha256": file_hash(prediction_path), "categories": ground_truth["categories"],
        "completed_image_ids": [image["id"] for image in selected], "prediction_count": len(predictions),
        "timing": {
            "warmup_iterations": args.warmup, "actual_timed_images": len(forward_seconds),
            "total_forward_seconds": sum(forward_seconds), "average_forward_ms_per_image": 1000 * mean(forward_seconds),
            "scope": "Synchronized ONNX graph forward and in-graph TopK; excludes preprocessing, transfers, coordinate restoration and scoring",
        },
        "math_settings": {"dtype": "float32", "batch_size": 1, "tf32": False},
    }
    write(output / "run.json", run)
    publish(output, run, ground_truth, annotation_path)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PROJECT_DIR / "dataset/coco2017")
    parser.add_argument("--output-dir", type=Path, help="Path to a new run directory")
    parser.add_argument("--device", default="musa:0", help="MUSA device or cpu for comparison")
    parser.add_argument("--limit", type=int, help="Process the first N images for a smoke run")
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    if not os.environ.get("YOLOV10S_ENV_READY"):
        start_s5000_environment()
    sys.path[:0] = [str(MODEL_DIR / "inference"), str(PROJECT_DIR / "detection")]
    run_inference(args)


if __name__ == "__main__":
    main()
