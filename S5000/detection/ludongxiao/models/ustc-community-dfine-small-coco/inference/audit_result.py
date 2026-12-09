"""Verify full COCO coverage, unchanged ground truth, predictions and timing evidence."""

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[3]
EXPECTED_EVALUATOR = "0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main():
    latest = read(ROOT / "result/latest_run.json")
    assert latest["state"] == "completed"
    folder = Path(latest["run_dir"])
    assert folder.parent == ROOT / "result"
    run = read(folder / "run.json")
    info = read(folder / "model_info.json")
    bundle = folder / "standardized_detection"
    metrics, protocol = read(bundle / "metrics.json"), read(bundle / "protocol.json")
    official_path = PROJECT / "dataset/coco2017/annotations/instances_val2017.json"
    official = read(official_path)
    assert read(bundle / "annotations.json") == official
    assert len(official["images"]) == 5000 and len(official["categories"]) == 80
    assert len(official["annotations"]) == 36781
    assert run["annotations_sha256"] == digest(official_path)
    image_ids = sorted(row["id"] for row in official["images"])
    classes = {row["id"] for row in official["categories"]}
    assert run["completed_image_ids"] == protocol["completed_image_ids"] == image_ids
    predictions = read(folder / "predictions.json")
    assert len(predictions) == run["prediction_count"] == protocol["prediction_count"]
    assert all(row["category_id"] in classes for row in predictions)
    assert digest(folder / "predictions.json") == digest(bundle / "predictions.json") == run["predictions_sha256"]
    del predictions
    with (folder / "forward_timings.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5000 and [int(row["image_id"]) for row in rows] == image_ids
    values = [float(row["forward_seconds"]) for row in rows]
    assert all(math.isfinite(value) and value > 0 for value in values)
    total = math.fsum(values)
    assert math.isclose(total, run["timing"]["total_forward_seconds"], abs_tol=1e-9)
    assert math.isclose(1000 * total / 5000, run["timing"]["average_forward_ms_per_image"], abs_tol=1e-12)
    assert metrics["scope"]["images"] == metrics["scope"]["completed_images"] == 5000
    assert metrics["scope"]["categories"] == 80 and metrics["inference_executed"] is False
    assert digest(PROJECT / "detection/evaluate.py") == latest["evaluator_sha256"] == EXPECTED_EVALUATOR
    assert read(ROOT / "result/runtime_validation.json")["status"] == "passed"
    assert info["device"] == "musa:0" and info["dtype"] == "float32"
    assert info["attention_implementation"] == "eager"
    assert run["math_settings"] == dict(dtype="float32", batch_size=1, tf32=False)
    report = dict(
        status="passed", model=run["model"], run_dir=str(folder),
        images=5000, categories=80, ground_truth_boxes=36781,
        predictions=run["prediction_count"], metrics=metrics["metrics"],
        average_forward_ms_per_image=1000 * total / 5000, total_forward_seconds=total,
        official_annotation_sha256=digest(official_path), evaluator_sha256=EXPECTED_EVALUATOR,
        weight_sha256=info["weight_sha256"], weight_revision=info["weight_revision"],
    )
    (folder / "delivery_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
