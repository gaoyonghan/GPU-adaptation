#!/usr/bin/env python3
"""Run the published Deformable DETR Detic weights on LVIS v1 val."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
from multiprocessing import get_context
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter, sleep


MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parents[3]
MODEL_ID = "facebook/deformable-detr-detic"
REVISION = "d51d3f354ab6b4f9cd5b2e7297377472163d57c1"
DATASET_ID = "lvis_v1_val"
WEIGHTS = MODEL_DIR / "weights"
MAX_DETECTIONS = 300


def start_s5000_environment():
    conda = Path.home() / "workspace/shared/miniconda3"
    base = conda / "envs/ludongxiao_musa"
    overlay = MODEL_DIR.parents[1] / "environment/.runtime/transformers-4.51.3-cpuvision"
    custom = os.environ.get("DETECTION_PYTHON")
    python = Path(custom).resolve() if custom else base / "bin/python3.10"
    env = os.environ.copy()
    libraries = [str(python.parent.parent / "lib"), str(conda / "lib"), "/usr/local/musa/lib"]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [*libraries, env.get("LD_LIBRARY_PATH")]))
    if not custom:
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(overlay), env.get("PYTHONPATH")]))
    env["DETIC_ENV_READY"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    os.execve(python, [str(python), "-u", str(MODEL_DIR / "inference.py"), *sys.argv[1:]], env)


def load_model(device):
    import torch
    from transformers import DeformableDetrForObjectDetection

    return DeformableDetrForObjectDetection.from_pretrained(
        WEIGHTS, use_safetensors=True, local_files_only=True, disable_custom_kernels=True,
        attn_implementation="eager", torch_dtype=torch.float32,
    ).eval().to(device)


def prepare_image(processor, path, wait_seconds=0):
    from PIL import Image

    deadline = monotonic() + wait_seconds
    while not path.is_file() and monotonic() < deadline:
        sleep(0.25)
    with Image.open(path) as image:
        return processor(images=image.convert("RGB"), return_tensors="pt")


def decode(logits, boxes, image, category_ids):
    import torch

    probability = logits[0].cpu().sigmoid()
    scores, indices = probability.flatten().topk(MAX_DETECTIONS)
    query_ids = indices // probability.shape[-1]
    labels = indices % probability.shape[-1]
    centers = boxes[0].cpu()[query_ids]
    width, height = image["width"], image["height"]
    half_size = centers[:, 2:] / 2
    corners = torch.cat((centers[:, :2] - half_size, centers[:, :2] + half_size), dim=1)
    corners *= corners.new_tensor([width, height, width, height])
    corners[:, 0::2].clamp_(0, width)
    corners[:, 1::2].clamp_(0, height)
    return [
        {"image_id": image["id"], "category_id": category_ids[label],
         "bbox": [left, top, right - left, bottom - top], "score": score}
        for (left, top, right, bottom), score, label in zip(corners.tolist(), scores.tolist(), labels.tolist())
        if score > 0 and right > left and bottom > top
    ]


def run_partition(job):
    device_name, images, dataset, category_ids, warmup, staging, wait_seconds = job
    import torch
    import torch_musa
    from transformers import DeformableDetrImageProcessor, __version__

    device = torch.device(device_name)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    if device.type == "musa":
        torch.musa.set_device(device)
    sync = torch.musa.synchronize if device.type == "musa" else torch.cpu.synchronize
    processor = DeformableDetrImageProcessor.from_pretrained(WEIGHTS, local_files_only=True)
    model = load_model(device)

    count = 0
    total_seconds = 0.0
    predictions_path = staging / "predictions.jsonl"
    timings_path = staging / "forward_timings.csv"
    with (
        torch.inference_mode(), ThreadPoolExecutor(max_workers=1) as prefetch,
        predictions_path.open("w", encoding="utf-8") as predictions,
        timings_path.open("w", newline="", encoding="utf-8") as timings,
    ):
        timing = csv.writer(timings)
        timing.writerow(["image_id", "file_name", "forward_seconds", "device"])
        pending = prefetch.submit(prepare_image, processor, dataset / "images" / images[0]["file_name"], wait_seconds)
        for index, image in enumerate(images):
            inputs = pending.result().to(device)
            if index + 1 < len(images):
                next_image = dataset / "images" / images[index + 1]["file_name"]
                pending = prefetch.submit(prepare_image, processor, next_image, wait_seconds)
            if index == 0:
                for _ in range(warmup):
                    model(**inputs)
            sync(device)
            started = perf_counter()
            raw = model(**inputs)
            sync(device)
            elapsed = perf_counter() - started
            total_seconds += elapsed
            timing.writerow([image["id"], image["file_name"], elapsed, str(device)])
            rows = decode(raw.logits, raw.pred_boxes, image, category_ids)
            if rows:
                predictions.write(json.dumps(rows, separators=(",", ":"), allow_nan=False)[1:-1] + "\n")
            count += len(rows)
            processed = index + 1
            if processed == 1 or processed % 100 == 0 or processed == len(images):
                print(f"{MODEL_ID} {device}: {processed}/{len(images)} images", flush=True)
    return {
        "device": str(device), "images": len(images), "predictions": count, "forward_seconds": total_seconds,
        "torch_version": torch.__version__, "transformers_version": __version__,
        "device_name": torch.musa.get_device_name(device) if device.type == "musa" else "CPU",
    }


def merge_partitions(partitions, output):
    with (output / "predictions.json").open("w", encoding="utf-8") as predictions:
        predictions.write("[\n")
        separator = ""
        for part in partitions:
            with (part / "predictions.jsonl").open(encoding="utf-8") as lines:
                for line in lines:
                    predictions.write(separator + line.rstrip("\n"))
                    separator = ",\n"
        predictions.write("\n]\n")

    with (output / "forward_timings.csv").open("w", newline="", encoding="utf-8") as timings:
        timings.write("image_id,file_name,forward_seconds,device\n")
        for part in partitions:
            with (part / "forward_timings.csv").open(newline="", encoding="utf-8") as rows:
                next(rows)
                shutil.copyfileobj(rows, timings)


def publish(output, run, ground_truth, annotation_path):
    from evaluate import COCO_SCHEMA, POLICY, file_hash, write

    bundle = output / "standardized_detection"
    bundle.mkdir()
    if run["scope"] == "full":
        shutil.copyfile(annotation_path, bundle / "annotations.json")
    else:
        selected = set(run["completed_image_ids"])
        subset = dict(ground_truth)
        subset["images"] = [image for image in ground_truth["images"] if image["id"] in selected]
        subset["annotations"] = [row for row in ground_truth["annotations"] if row["image_id"] in selected]
        write(bundle / "annotations.json", subset)
    shutil.copyfile(output / "predictions.json", bundle / "predictions.json")
    write(bundle / "protocol.json", {
        "schema": COCO_SCHEMA, "evaluation": POLICY, "scoring_ready": True, "model": MODEL_ID,
        "dataset": {"id": DATASET_ID, "scope": run["scope"], "ground_truth": "official LVIS v1 val bbox",
                    "ground_truth_source_sha256": run["annotations_sha256"],
                    "category_ids": [category["id"] for category in ground_truth["categories"]]},
        "completed_image_ids": run["completed_image_ids"], "prediction_count": run["prediction_count"],
        "artifact_sha256": {"annotations.json": file_hash(bundle / "annotations.json"),
                            "predictions.json": run["predictions_sha256"]},
    })
    write(output / "inference_output.json", {
        "state": "completed", "task": "detection", "scoring_ready": True, "bundles": [bundle.name],
    })


def run_inference(args):
    from evaluate import file_hash, read, write

    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    dataset = args.dataset.resolve()
    annotation_path = dataset / "annotations/lvis_v1_val_bbox.json"
    ground_truth = read(annotation_path)
    images = sorted(ground_truth["images"], key=lambda image: image["id"])
    selected = images[:args.limit]
    category_ids = sorted(row["id"] for row in ground_truth["categories"])
    devices = args.devices[:len(selected)]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = (args.output_dir or MODEL_DIR / "result" / f"{DATASET_ID}_{stamp}").resolve()
    output.mkdir(parents=True)
    with TemporaryDirectory(prefix=".workers-", dir=output) as temporary:
        partitions = [Path(temporary) / str(index) for index in range(len(devices))]
        jobs = []
        for index, (device, part) in enumerate(zip(devices, partitions)):
            part.mkdir()
            start = index * len(selected) // len(devices)
            stop = (index + 1) * len(selected) // len(devices)
            jobs.append((device, selected[start:stop], dataset, category_ids, args.warmup, part, args.wait_for_images))
        if len(jobs) == 1:
            workers = [run_partition(jobs[0])]
        else:
            with ProcessPoolExecutor(len(jobs), mp_context=get_context("spawn")) as pool:
                workers = list(pool.map(run_partition, jobs))
        merge_partitions(partitions, output)

    total = sum(worker["forward_seconds"] for worker in workers)
    write(output / "model_info.json", {
        "repository": MODEL_ID, "revision": REVISION, "weight_source_path": "model.safetensors",
        "weight_sha256": file_hash(WEIGHTS / "model.safetensors"), "num_queries": 300,
        "categories": len(category_ids), "class_ids_in_model_order": category_ids,
        "postprocess": "CPU sigmoid, global query/class TopK, original-image xywh", "max_detections": MAX_DETECTIONS,
        "attention": "eager, native PyTorch multi-scale grid_sample", "processor": read(WEIGHTS / "preprocessor_config.json"),
        "torch_version": workers[0]["torch_version"], "transformers_version": workers[0]["transformers_version"],
    })
    run = {
        "schema": "coco-bbox-inference/v1", "model": MODEL_ID, "dataset": DATASET_ID,
        "scope": "full" if len(selected) == len(images) else "subset", "devices": devices, "workers": workers,
        "musa_visible_devices": os.environ.get("MUSA_VISIBLE_DEVICES"), "command": [sys.executable, *sys.argv],
        "dataset_directory": str(dataset), "categories": ground_truth["categories"],
        "annotations_sha256": file_hash(annotation_path), "predictions_sha256": file_hash(output / "predictions.json"),
        "completed_image_ids": [image["id"] for image in selected],
        "prediction_count": sum(worker["predictions"] for worker in workers),
        "timing": {"warmup_iterations_per_device": args.warmup, "actual_timed_images": len(selected),
                   "total_forward_seconds": total, "average_forward_ms_per_image": 1000 * total / len(selected),
                   "scope": "Synchronized per-image model forward; excludes preprocessing, transfers, decoding and scoring"},
        "math_settings": {"dtype": "float32", "batch_size": 1, "tf32": False},
    }
    write(output / "run.json", run)
    publish(output, run, ground_truth, annotation_path)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PROJECT_DIR / "dataset/lvis_v1")
    parser.add_argument("--output-dir", type=Path, help="Path to a new run directory")
    parser.add_argument("--devices", nargs="+", default=["musa:0"], help="Devices for independent image partitions")
    parser.add_argument("--limit", type=int, help="Process the first N images for a smoke run")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--wait-for-images", type=int, default=0, help="Seconds to wait for each image during dataset staging")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    if not os.environ.get("DETIC_ENV_READY"):
        start_s5000_environment()
    sys.path.insert(0, str(PROJECT_DIR / "detection"))
    run_inference(args)


if __name__ == "__main__":
    main()
