"""Merge WildDet3D shards and score the official text-prompt benchmark."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import torch_musa
from wilddet3d.eval.detect3d import Detect3DEvaluator

from m27_iou import load_cpu_iou


ANNOTATION = "InTheWild_v3_val"
ANNOTATION_SHA = "3480126cea309ea1b8724753fe574c5b6a077b8d0cf290b1b8e0f30872221370"


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def score_predictions(annotation, categories, predictions):
    load_cpu_iou()
    class_map = {row["name"]: row["id"] for row in categories}
    det_map = {name: i for i, name in enumerate(sorted(class_map))}
    evaluator = Detect3DEvaluator(
        det_map=det_map, cat_map=class_map, annotation=str(annotation), iou_type="bbox",
        eval_prox=False, num_columns=4, freq_rare_thresh=5, freq_freq_thresh=20,
    )
    evaluator._predictions = predictions
    return evaluator.evaluate("3D")


def score(data, run):
    annotation = data / "annotations" / f"{ANNOTATION}.json"
    raw = annotation.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == ANNOTATION_SHA
    truth = json.loads(raw)
    expected = sorted(row["id"] for row in truth["images"])
    predictions, coverage, seconds = [], [], []
    shard_dirs = sorted(path for path in run.glob("shard_*") if path.is_dir())
    for shard in shard_dirs:
        ids = read(shard / "detection_bbox_coverage.json")
        timing = read(shard / "timing.json")["calls_seconds"]
        assert len(ids) == len(timing)
        assert sorted(ids) == read(shard / "expected_ids.json")
        coverage.extend(ids)
        seconds.extend(timing)
        predictions.extend(read(shard / "native_predictions/detection_bbox/3D/detect_3D_results.json"))
    assert sorted(coverage) == expected and len(coverage) == 2470
    assert all(value > 0 and math.isfinite(value) for value in seconds)
    write(run / "predictions_3d.json", predictions)
    write(run / "forward_timings.json", dict(image_ids=coverage, forward_seconds=seconds))

    metrics, details = score_predictions(annotation, truth["categories"], predictions)
    scores = {name: float(value) if math.isfinite(float(value)) else None for name, value in metrics.items()}
    forward_ms = 1000 * mean(seconds)
    write(run / "metrics.json", dict(
        model="allenai/WildDet3D", dataset="WildDet3D-Bench (InTheWild v3 val)", prompt="text",
        images=len(coverage), predictions=len(predictions), iou_3d_thresholds=[round(i * 0.05, 2) for i in range(1, 11)],
        metrics=scores, mean_forward_ms=forward_ms, timing_scope="Synchronized native model call including built-in postprocessing",
        annotation_sha256=ANNOTATION_SHA, shards=len(shard_dirs),
    ))
    (run / "native_metrics.log").write_text(details + "\n")
    summary = "\n".join([
        "allenai/WildDet3D | WildDet3D-Bench (InTheWild v3 val) | MTT S5000 (MUSA)",
        f"Images: {len(coverage)}",
        f"AP3D: {scores['AP'] * 100:.6f}%",
        f"AP50_3D: {scores['AP50'] * 100:.6f}%",
        f"Mean synchronized model forward: {forward_ms:.6f} ms/image",
    ]) + "\n"
    (run / "summary.txt").write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    score(args.data, args.run)
