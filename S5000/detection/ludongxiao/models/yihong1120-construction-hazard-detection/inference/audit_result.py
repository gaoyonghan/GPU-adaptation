"""Audit the original YOLO26x COCO person run and its complete image/timing scope."""

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[3]
IDS = {1}
EVALUATOR = "0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main():
    latest = read(ROOT / "result/latest_run.json")
    assert latest["state"] == "completed" and latest["variant"] == "YOLO26x"
    folder = Path(latest["run_dir"])
    assert folder.parent == ROOT / "result"
    run, info = read(folder / "run.json"), read(folder / "model_info.json")
    bundle = folder / "standardized_detection"
    metrics, protocol = read(bundle / "metrics.json"), read(bundle / "protocol.json")
    official_path = PROJECT / "dataset/coco2017/annotations/instances_val2017.json"
    official, actual = read(official_path), read(bundle / "annotations.json")
    assert len(official["images"]) == 5000 and len(official["annotations"]) == 36781
    assert actual["images"] == official["images"]
    assert actual["categories"] == [row for row in official["categories"] if row["id"] in IDS]
    assert actual["annotations"] == [row for row in official["annotations"] if row["category_id"] in IDS]
    assert run["annotations_sha256"] == digest(official_path)
    image_ids = sorted(row["id"] for row in official["images"])
    assert run["completed_image_ids"] == protocol["completed_image_ids"] == image_ids
    predictions = read(folder / "predictions.json")
    assert len(predictions) == run["prediction_count"] == protocol["prediction_count"]
    assert all(row["category_id"] in IDS for row in predictions)
    assert digest(folder / "predictions.json") == digest(bundle / "predictions.json") == run["predictions_sha256"]
    with (folder / "forward_timings.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5000 and [int(row["image_id"]) for row in rows] == image_ids
    seconds = [float(row["forward_seconds"]) for row in rows]
    assert all(math.isfinite(value) and value > 0 for value in seconds)
    total = math.fsum(seconds)
    assert math.isclose(total, run["timing"]["total_forward_seconds"], abs_tol=1e-9)
    assert math.isclose(1000 * total / 5000, run["timing"]["average_forward_ms_per_image"], abs_tol=1e-12)
    assert metrics["scope"]["images"] == metrics["scope"]["completed_images"] == 5000
    assert metrics["scope"]["categories"] == 1 and metrics["inference_executed"] is False
    assert digest(PROJECT / "detection/evaluate.py") == latest["evaluator_sha256"] == EVALUATOR
    assert read(ROOT / "result/runtime_validation.json")["status"] == "passed"
    assert info["device"] == "musa:0" and info["dtype"] == "float32"
    assert info["variant"] == "YOLO26x PyTorch checkpoint"
    assert info["weight_source_path"] == "models/yolo26/pt/yolo26x.pt"
    assert run["math_settings"] == dict(dtype="float32", batch_size=1, tf32=False)
    assert run["timing"]["warmup_iterations"] == 20
    assert info["end2end"] is True and info["nms"] is False
    assert info["training_ultralytics_version"] == "8.4.105"
    assert info["inference_ultralytics_version"] == "8.4.113"
    report = dict(
        status="passed", model=run["model"], variant="YOLO26x", run_dir=str(folder),
        images=5000, categories=actual["categories"], ground_truth_boxes=len(actual["annotations"]),
        positive_images=len({row["image_id"] for row in actual["annotations"]}),
        predictions=len(predictions), metrics=metrics["metrics"],
        average_forward_ms_per_image=1000 * total / 5000, total_forward_seconds=total,
        official_annotation_sha256=digest(official_path), evaluator_sha256=EVALUATOR,
        weight_sha256=info["weight_sha256"], weight_revision=info["weight_revision"],
        ground_truth_by_category={str(key): sum(row["category_id"] == key for row in actual["annotations"]) for key in sorted(IDS)},
    )
    (folder / "delivery_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
