#!/usr/bin/env python3
"""Run Qualcomm Lightweight Face Detection on WIDER FACE val."""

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
MODEL_ID = "qualcomm/Lightweight-Face-Detection"
DATASET_ID = "wider_face_val"
WEIGHTS = MODEL_DIR / "weights/QFD_V3_superlite_060525_50_pickled.pt"
REFERENCED_MODEL_CARD = "dc505258de8bdf6da68297c87c72079c345e3763"
SOURCE_REVISION = "fa65d90bc15ed7522aff869210ca9c8d4d2c8f5d"
FACE_CATEGORY = {"id": 1, "name": "face"}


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
    env["QFD_ENV_READY"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    os.execve(python, [str(python), "-u", str(MODEL_DIR / "inference.py"), *sys.argv[1:]], env)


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
            "id": DATASET_ID, "scope": run["scope"], "category_ids": [FACE_CATEGORY["id"]],
            "ground_truth": "WIDER FACE val converted to COCO bbox",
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
    import torch
    import torch_musa
    import torchvision
    from evaluate import file_hash, read, write
    from face_boxes import (
        INPUT_HEIGHT, INPUT_WIDTH, NMS_IOU, SCORE_THRESHOLD, STRIDE, TOP_K,
        decode_boxes, prepare_image, restore_boxes,
    )
    from network import load_model

    device = torch.device(args.device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    synchronize = torch.musa.synchronize if device.type == "musa" else torch.cpu.synchronize
    model = load_model(WEIGHTS, device)

    dataset = args.dataset.resolve()
    annotation_path = dataset / "annotations.json"
    ground_truth = read(annotation_path)
    images = sorted(ground_truth["images"], key=lambda image: image["id"])
    selected = images[:args.limit]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = (args.output_dir or MODEL_DIR / "result" / f"{DATASET_ID}_{stamp}").resolve()
    output.mkdir(parents=True)
    predictions = []
    forward_seconds = []
    with torch.inference_mode(), (output / "forward_timings.csv").open("w", newline="") as stream:
        timings = csv.writer(stream)
        timings.writerow(["image_id", "file_name", "forward_seconds"])
        for index, image in enumerate(selected, start=1):
            tensor, scale, padding, size = prepare_image(dataset / "images" / image["file_name"])
            tensor = tensor.to(device)
            if index == 1:
                for _ in range(args.warmup):
                    model(tensor)
            synchronize(device)
            started = perf_counter()
            heatmap, distances, landmarks = model(tensor)
            synchronize(device)
            elapsed = perf_counter() - started
            timings.writerow([image["id"], image["file_name"], elapsed])
            forward_seconds.append(elapsed)

            boxes, scores = decode_boxes(heatmap.cpu(), distances.cpu())
            for bbox, score in restore_boxes(boxes, scores, scale, padding, size):
                predictions.append({
                    "image_id": image["id"], "category_id": FACE_CATEGORY["id"],
                    "bbox": bbox, "score": score,
                })
            if index == 1 or index % 100 == 0 or index == len(selected):
                print(f"{MODEL_ID}: {index}/{len(selected)} images", flush=True)

    prediction_path = output / "predictions.json"
    write(prediction_path, predictions)
    write(output / "model_info.json", {
        "repository": MODEL_ID, "model_card_revision": REFERENCED_MODEL_CARD,
        "source_release": "v0.68.0", "source_revision": SOURCE_REVISION,
        "weight_asset_version": 3, "weight_source_path": WEIGHTS.name, "weight_sha256": file_hash(WEIGHTS),
        "backend": "PyTorch", "torch_version": torch.__version__, "torchvision_version": torchvision.__version__,
        "input_shape": [1, 1, INPUT_HEIGHT, INPUT_WIDTH], "input_color": "grayscale",
        "output_heads": ["heatmap", "bbox", "landmark"],
        "postprocess": {"device": "cpu", "stride": STRIDE, "top_k": TOP_K, "score_threshold": SCORE_THRESHOLD,
                        "nms_iou": NMS_IOU, "optional_in_frame_bbox_expansion": 1.1},
        "category_mapping": [{"model_id": 0, "model_name": "face", "category_id": FACE_CATEGORY["id"]}],
    })
    run = {
        "schema": "coco-bbox-inference/v1", "model": MODEL_ID, "dataset": DATASET_ID,
        "scope": "full" if len(selected) == len(images) else "subset", "device": str(device),
        "gpu_name": torch.musa.get_device_name(device) if device.type == "musa" else None,
        "musa_visible_devices": os.environ.get("MUSA_VISIBLE_DEVICES"), "command": [sys.executable, *sys.argv],
        "dataset_directory": str(dataset), "annotations_sha256": file_hash(annotation_path),
        "predictions_sha256": file_hash(prediction_path), "categories": [FACE_CATEGORY],
        "completed_image_ids": [image["id"] for image in selected], "prediction_count": len(predictions),
        "timing": {
            "warmup_iterations": args.warmup, "actual_timed_images": len(forward_seconds),
            "total_forward_seconds": sum(forward_seconds), "average_forward_ms_per_image": 1000 * mean(forward_seconds),
            "scope": "Synchronized forward for all three heads; excludes preprocessing, transfers, decoding, NMS and scoring",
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
    if not os.environ.get("QFD_ENV_READY"):
        start_s5000_environment()
    sys.path[:0] = [str(MODEL_DIR / "inference"), str(PROJECT_DIR / "detection")]
    run_inference(args)


if __name__ == "__main__":
    main()
