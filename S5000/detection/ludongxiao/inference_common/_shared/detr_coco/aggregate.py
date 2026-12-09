"""Collect DETR shards and score COCO boxes and semantic pixel counts."""

import argparse
import csv
import json
from pathlib import Path
import shutil
from statistics import mean, median
import sys

import numpy as np


PROJECT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT / "detection"))
from evaluate import COCO_SCHEMA, POLICY, file_hash, read, write


def collect(run):
    bundle = run / "standardized_detection"
    bundle.mkdir()
    shards = sorted(path for path in run.glob("shard_*") if path.is_dir())
    info = [read(shard / "model_info.json") for shard in shards]
    model = info[0]
    annotation = PROJECT / "dataset" / model["dataset_dir"] / model["annotations"]
    truth = read(annotation)
    shutil.copyfile(annotation, bundle / "annotations.json")
    timings, predictions = [], []
    for shard in shards:
        with (shard / "forward_timings.csv").open() as elapsed, (shard / "predictions.jsonl").open() as results:
            for row, line in zip(csv.DictReader(elapsed), results, strict=True):
                batch = json.loads(line)
                assert all(item["image_id"] == int(row["image_id"]) for item in batch)
                timings.append(row)
                predictions.extend(batch)
    timings.sort(key=lambda row: int(row["image_id"]))
    ids = [int(row["image_id"]) for row in timings]
    assert ids == sorted(image["id"] for image in truth["images"]) and len(ids) == model["expected_images"]
    write(bundle / "predictions.json", predictions)
    with (run / "forward_timings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(timings[0]))
        writer.writeheader()
        writer.writerows(timings)
    dataset = dict(id=model["dataset_dir"], name=model["dataset_name"], split=model["split"], scope="full")
    write(bundle / "protocol.json", dict(
        schema=COCO_SCHEMA, scoring_ready=True, model=model["model"], dataset=dataset, evaluation=POLICY,
        completed_image_ids=ids, prediction_count=len(predictions),
        artifact_sha256={name: file_hash(bundle / name) for name in ("annotations.json", "predictions.json")},
    ))
    write(run / "inference_output.json", dict(state="completed", task="detection", scoring_ready=True, bundles=[bundle.name]))
    elapsed_ms = [1000 * float(row["forward_seconds"]) for row in timings]
    write(run / "run.json", dict(
        model=model["model"], dataset=dataset, device="MTT S5000 (MUSA)", timed_images=len(ids),
        batch_size=1, dtype="float32", warmup_per_shard=model["warmup"],
        average_forward_ms_per_image=mean(elapsed_ms), median_forward_ms_per_image=median(elapsed_ms),
        physical_devices=[item["physical_device"] for item in info], prediction_count=len(predictions),
    ))
    write(run / "model_info.json", model)
    if model["backend"] == "segmentation":
        counts = []
        for shard in shards:
            counts.extend(json.loads(line) for line in (shard / "pixel_counts.jsonl").read_text().splitlines())
        assert len(counts) == len(ids)
        pixel = np.asarray(counts, dtype=np.int64).sum(axis=0)
        f1 = 2 * pixel[:, 0] / np.maximum(1, 2 * pixel[:, 0] + pixel[:, 1] + pixel[:, 2])
        names = ["Background"] + [row["name"] for row in sorted(truth["categories"], key=lambda row:row["id"])]
        write(run / "semantic_metrics.json", dict(
            pixel_F1=dict(zip(names, f1.tolist())), macro_F1_foreground=float(f1[1:].mean()),
            micro_F1_all=float(2 * pixel[:, 0].sum() / (2 * pixel[:, 0].sum() + pixel[:, 1:].sum())),
            mask_score_threshold=0.4, mask_threshold=0.5, pixel_counts=pixel.tolist(),
        ))


def summarize(run):
    metrics = read(run / "standardized_detection/metrics.json")["metrics"]
    info = read(run / "run.json")
    dataset = info["dataset"]
    lines = [
        f"{info['model']} | {dataset['name']} {dataset['split']} | MTT S5000 (MUSA)",
        f"Images: {info['timed_images']}",
        f"AP: {metrics['AP'] * 100:.6f}%",
        f"AP50: {metrics['AP50'] * 100:.6f}%",
        f"Mean synchronized model forward: {info['average_forward_ms_per_image']:.6f} ms/image",
    ]
    semantic = run / "semantic_metrics.json"
    if semantic.exists():
        lines.append(f"Foreground macro pixel F1: {read(semantic)['macro_F1_foreground'] * 100:.6f}%")
    summary = "\n".join(lines) + "\n"
    (run / "summary.txt").write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "summarize"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    {"collect": collect, "summarize": summarize}[args.stage](args.run)
