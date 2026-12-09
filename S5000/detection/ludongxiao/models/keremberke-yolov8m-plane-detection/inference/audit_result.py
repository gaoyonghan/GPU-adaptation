"""Audit a completed airplane run against the unmodified official COCO inputs."""

import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[3]
EXPECTED_EVALUATOR = "0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    latest = read(ROOT / "result/latest_run.json")
    assert latest["state"] == "completed"
    run_dir = Path(latest["run_dir"])
    assert run_dir.parent == ROOT / "result"
    run = read(run_dir / "run.json")
    model_info = read(run_dir / "model_info.json")
    bundle = run_dir / "standardized_detection"
    metrics = read(bundle / "metrics.json")
    protocol = read(bundle / "protocol.json")
    annotation_path = PROJECT / "dataset/coco2017/annotations/instances_val2017.json"
    official = read(annotation_path)
    actual_gt = read(bundle / "annotations.json")
    assert actual_gt["images"] == official["images"]
    assert len(actual_gt["images"]) == 5000
    assert actual_gt["categories"] == [row for row in official["categories"] if row["id"] == 5]
    assert actual_gt["annotations"] == [row for row in official["annotations"] if row["category_id"] == 5]
    assert len(actual_gt["annotations"]) == 143
    assert run["annotations_sha256"] == digest(annotation_path)
    image_ids = sorted(row["id"] for row in official["images"])
    assert run["completed_image_ids"] == image_ids
    assert protocol["completed_image_ids"] == image_ids
    predictions = read(run_dir / "predictions.json")
    assert len(predictions) == run["prediction_count"]
    assert all(row["category_id"] == 5 for row in predictions)
    assert digest(run_dir / "predictions.json") == digest(bundle / "predictions.json") == run["predictions_sha256"]
    with (run_dir / "forward_timings.csv").open(newline="") as stream:
        times = list(csv.DictReader(stream))
    assert len(times) == 5000
    assert [int(row["image_id"]) for row in times] == image_ids
    values = [float(row["forward_seconds"]) for row in times]
    assert all(math.isfinite(value) and value > 0 for value in values)
    total = math.fsum(values)
    assert math.isclose(total, run["timing"]["total_forward_seconds"], abs_tol=1e-9)
    assert math.isclose(1000 * total / 5000, run["timing"]["average_forward_ms_per_image"], abs_tol=1e-12)
    assert metrics["scope"]["images"] == metrics["scope"]["completed_images"] == 5000
    assert metrics["scope"]["categories"] == 1
    assert metrics["inference_executed"] is False
    assert digest(PROJECT / "detection/evaluate.py") == EXPECTED_EVALUATOR
    assert latest["evaluator_sha256"] == EXPECTED_EVALUATOR
    assert read(ROOT / "result/runtime_validation.json")["status"] == "passed"
    assert model_info["device"] == "musa:0" and model_info["dtype"] == "float32"
    assert run["math_settings"] == dict(dtype="float32", batch_size=1, tf32=False)
    report = dict(
        status="passed", run_dir=str(run_dir), model=run["model"],
        images=5000, positive_images=len({row["image_id"] for row in actual_gt["annotations"]}),
        ground_truth_boxes=143, category_id=5, category_name="airplane",
        official_annotation_sha256=digest(annotation_path), derived_annotation_sha256=digest(bundle / "annotations.json"),
        evaluator_sha256=EXPECTED_EVALUATOR, predictions=len(predictions),
        metrics=metrics["metrics"], total_forward_seconds=total,
        average_forward_ms_per_image=1000 * total / 5000,
        model_info=model_info,
    )
    (run_dir / "delivery_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
