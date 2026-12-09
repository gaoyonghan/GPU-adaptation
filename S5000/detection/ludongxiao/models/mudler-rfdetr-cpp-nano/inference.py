"""Evaluate the published RF-DETR Nano GGUF on COCO 2017."""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parents[3]
MODEL = "mudler/rfdetr-cpp-nano"
DATASET = "COCO2017"
WEIGHT = MODEL_DIR / "weights/rfdetr-nano-f16.gguf"
MODEL_REVISION = "c3dc0c037df499f5503545247df6618415fca643"
CPP_REVISION = "98d0f381b832ef08a608b65c7dd78db066ed8b9a"
GGML_REVISION = "e705c5fed490514458bdd2eaddc43bd098fcce9b"

sys.path.insert(0, str(PROJECT_DIR / "detection"))
from evaluate import COCO_SCHEMA, POLICY, file_hash, read, write


def publish(output, run, ground_truth, annotation_path):
    bundle = output / "standardized_detection"
    bundle.mkdir()
    annotation = bundle / "annotations.json"
    if run["scope"] == "full":
        shutil.copyfile(annotation_path, annotation)
    else:
        image_ids = set(run["completed_image_ids"])
        subset = dict(ground_truth)
        subset["images"] = [row for row in ground_truth["images"] if row["id"] in image_ids]
        subset["annotations"] = [
            row for row in ground_truth["annotations"] if row["image_id"] in image_ids
        ]
        write(annotation, subset)
    shutil.copyfile(output / "predictions.json", bundle / "predictions.json")
    write(bundle / "protocol.json", {
        "schema": COCO_SCHEMA, "scoring_ready": True, "model": MODEL, "evaluation": POLICY,
        "dataset": {
            "id": DATASET, "split": "val2017", "scope": run["scope"], "ground_truth": "official",
            "ground_truth_source_sha256": run["annotations_sha256"],
        },
        "completed_image_ids": run["completed_image_ids"],
        "prediction_count": run["prediction_count"],
        "artifact_sha256": {
            "annotations.json": file_hash(annotation),
            "predictions.json": run["predictions_sha256"],
        },
    })
    write(output / "inference_output.json", {
        "state": "completed", "task": "detection", "scoring_ready": True, "bundles": [bundle.name],
    })


def run_inference(args):
    dataset = args.dataset.resolve()
    annotation = dataset / "annotations/instances_val2017.json"
    truth = read(annotation)
    images = sorted(truth["images"], key=lambda row: row["id"])
    selected = images[:args.limit]
    image_list = "".join(
        f"{row['id']} {json.dumps(str(dataset / 'val2017' / row['file_name']), ensure_ascii=False)}\n"
        for row in selected
    )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = (args.output_dir or MODEL_DIR / "result" / f"coco2017_val_{timestamp}").resolve()
    output.mkdir(parents=True)
    binary = MODEL_DIR / f"build-{args.device}" / "bin/rfdetr-coco"
    env = os.environ.copy()
    if args.device == "musa":
        env["LD_LIBRARY_PATH"] = "/usr/local/musa/lib" + (
            ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
        )
    subprocess.run(
        [binary, WEIGHT, str(args.threads), str(args.warmup)],
        input=image_list, text=True, encoding="utf-8", cwd=output, env=env, check=True,
    )

    with (output / "model.tsv").open() as stream:
        info = dict(csv.reader(stream, delimiter="\t"))
    with (output / "classes.tsv").open() as stream:
        labels = [name for _, name in csv.reader(stream, delimiter="\t")]
    category_names = {row["id"]: row["name"] for row in truth["categories"]}
    if {index: name for index, name in enumerate(labels) if name} != category_names:
        raise ValueError("GGUF labels differ from COCO category IDs or names")
    with (output / "forward_timings.csv").open() as stream:
        timings = list(csv.DictReader(stream))
    image_ids = [row["id"] for row in selected]
    if [(int(row["image_id"]), row["file_name"]) for row in timings] != [
        (row["id"], row["file_name"]) for row in selected
    ]:
        raise ValueError("Recorded timings do not cover the selected COCO images exactly")
    seconds = [float(row["forward_seconds"]) for row in timings]

    prediction_path = output / "predictions.json"
    prediction_count = 0
    with (output / "native_predictions.csv").open() as source, prediction_path.open("w") as target:
        target.write("[\n")
        for row in csv.DictReader(source):
            x1, y1, x2, y2 = (float(row[field]) for field in ("x1", "y1", "x2", "y2"))
            prediction = {
                "image_id": int(row["image_id"]), "category_id": int(row["category_id"]),
                "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(row["score"]),
            }
            if prediction_count:
                target.write(",\n")
            target.write(json.dumps(prediction, separators=(",", ":"), allow_nan=False))
            prediction_count += 1
        target.write("\n]\n")

    write(output / "model_info.json", {
        "repository": MODEL, "weight_revision": MODEL_REVISION, "weight_file": WEIGHT.name,
        "weight_sha256": file_hash(WEIGHT), "rfdetr_cpp_revision": CPP_REVISION,
        "ggml_revision": GGML_REVISION, "variant": info["variant"],
        "input_size": [int(info["input_size"])] * 2, "patch_size": int(info["patch_size"]),
        "decoder_layers": int(info["decoder_layers"]), "queries": int(info["queries"]),
        "preprocess": info["preprocess"], "class_names_by_logit": labels,
        "postprocessing": "Native per-query class argmax and sigmoid, no score cutoff or NMS",
    })
    run = {
        "schema": "coco-bbox-inference/v1", "model": MODEL, "dataset": DATASET, "split": "val2017",
        "scope": "full" if len(selected) == len(images) else "subset", "device": args.device,
        "backend": info["backend"], "device_name": info["device"],
        "musa_visible_devices": env.get("MUSA_VISIBLE_DEVICES") if args.device == "musa" else None,
        "command": [sys.executable, *sys.argv], "dataset_directory": str(dataset),
        "annotations_sha256": file_hash(annotation), "predictions_sha256": file_hash(prediction_path),
        "completed_image_ids": image_ids, "prediction_count": prediction_count,
        "timing": {
            "warmup_iterations": args.warmup, "actual_timed_images": len(seconds),
            "total_forward_seconds": sum(seconds), "average_forward_ms_per_image": 1000 * mean(seconds),
            "scope": "Synchronized native forward, including internal graph transfers and CPU operations",
        },
        "math_settings": {"weights": "GGUF F16 (mixed F16/F32)", "batch_size": 1, "cpu_threads": args.threads},
    }
    write(output / "run.json", run)
    publish(output, run, truth, annotation)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PROJECT_DIR / "dataset/coco2017")
    parser.add_argument("--output-dir", type=Path, help="New run directory")
    parser.add_argument("--device", choices=["musa", "cpu"], default="musa")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=20)
    run_inference(parser.parse_args())


if __name__ == "__main__":
    main()
