"""Audit the original DETR checkpoint, complete COCO80 run and its evidence."""

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[3]
MODEL = "ciasimbaya/ObjectDetection"
REVISION = "6c6e713f620ab5b653f8426a202eaa1c61feefcf"
WEIGHT = "7bd3d719aaea1dc63844e7ced0c820fa5e4cc7b041beea54f18559a88717f287"
ANNOTATIONS = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
EVALUATOR = "0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10"
POLICY = dict(
    iou_type="bbox",
    iou_thresholds=[(50 + 5 * i) / 100 for i in range(10)],
    recall_thresholds=[i / 100 for i in range(101)],
    max_detections=[1, 10, 100],
    area_ranges=[[0, 1e10], [0, 1024], [1024, 9216], [9216, 1e10]],
    area_labels=["all", "small", "medium", "large"],
    use_categories=True, score_unit="fraction", undefined_metric=None,
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def content_digest(value):
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def main():
    latest_path = ROOT / "result/latest_run.json"
    latest = read(latest_path)
    assert latest["state"] == "completed" and latest["model"] == MODEL
    folder = Path(latest["run_dir"]).resolve(strict=True)
    assert folder.parent == (ROOT / "result").resolve()
    run, info = read(folder / "run.json"), read(folder / "model_info.json")
    bundle = folder / "standardized_detection"
    metrics, protocol = read(bundle / "metrics.json"), read(bundle / "protocol.json")
    official_path = PROJECT / "dataset/coco2017/annotations/instances_val2017.json"
    official = read(official_path)
    assert digest(official_path) == run["annotations_sha256"] == ANNOTATIONS
    assert read(bundle / "annotations.json") == official
    assert len(official["images"]) == 5000 and len(official["categories"]) == 80
    assert len(official["annotations"]) == 36781
    image_ids = sorted(row["id"] for row in official["images"])
    images = {row["id"]: row for row in official["images"]}
    classes = {row["id"]: row["name"] for row in official["categories"]}
    assert len(images) == 5000 and len(classes) == 80
    assert run["completed_image_ids"] == protocol["completed_image_ids"] == image_ids
    assert run["model"] == protocol["model"] == metrics["model"] == MODEL
    assert run["dataset"] == "coco2017_val" and run["scope"] == "full"
    assert {row["id"]: row["name"] for row in run["categories"]} == classes
    assert protocol["schema"] == metrics["protocol"] == "model-eval/score-coco-bbox/v1"
    assert protocol["scoring_ready"] is True
    assert protocol["evaluation"] == metrics["evaluation"] == POLICY
    assert protocol.get("new_metric_policy", False) is False
    assert metrics["new_metric_policy"] is False
    assert protocol["dataset"] == metrics["dataset"] == dict(
        id="coco2017_val", scope="full", ground_truth="official",
        ground_truth_source_sha256=ANNOTATIONS,
    )
    output_manifest = read(folder / "inference_output.json")
    assert output_manifest == dict(
        state="completed", task="detection", scoring_ready=True,
        bundles=["standardized_detection"],
    )

    predictions = read(folder / "predictions.json")
    assert 0 < len(predictions) <= 5000 * 100
    assert len(predictions) == run["prediction_count"] == protocol["prediction_count"]
    counts = {image_id: 0 for image_id in image_ids}
    for row in predictions:
        assert set(row) == {"image_id", "category_id", "bbox", "score"}
        assert type(row["image_id"]) is int and row["image_id"] in images
        assert type(row["category_id"]) is int and row["category_id"] in classes
        assert finite(row["score"]) and 0 <= row["score"] <= 1
        box = row["bbox"]
        assert isinstance(box, list) and len(box) == 4 and all(map(finite, box))
        assert box[2] > 0 and box[3] > 0
        counts[row["image_id"]] += 1
    assert max(counts.values()) <= 100
    prediction_hash = digest(folder / "predictions.json")
    assert prediction_hash == digest(bundle / "predictions.json") == run["predictions_sha256"]
    assert protocol["artifact_sha256"] == metrics["input_sha256"] == {
        "annotations.json": digest(bundle / "annotations.json"),
        "predictions.json": prediction_hash,
    }
    assert metrics["input_content_sha256"] == dict(
        annotations=content_digest(official), predictions=content_digest(predictions)
    )
    assert metrics["protocol_sha256"] == content_digest(protocol)
    del predictions

    with (folder / "forward_timings.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5000 and [int(row["image_id"]) for row in rows] == image_ids
    assert all(row["file_name"] == images[int(row["image_id"])]["file_name"] for row in rows)
    values = [float(row["forward_seconds"]) for row in rows]
    assert all(math.isfinite(value) and value > 0 for value in values)
    total = math.fsum(values)
    assert run["timing"]["actual_timed_images"] == 5000
    assert run["timing"]["warmup_iterations"] == 20
    assert math.isclose(total, run["timing"]["total_forward_seconds"], rel_tol=0, abs_tol=1e-9)
    assert math.isclose(1000 * total / 5000, run["timing"]["average_forward_ms_per_image"], rel_tol=0, abs_tol=1e-12)
    assert run["device"] == info["device"] == "musa:0" and info["dtype"] == "float32"
    assert info["attention_implementation"] == "eager"
    assert run["math_settings"] == dict(dtype="float32", batch_size=1, tf32=False)
    assert metrics["scope"] == dict(
        images=5000, completed_images=5000, categories=80,
        predictions=run["prediction_count"],
        empty_prediction_images=sum(value == 0 for value in counts.values()),
    )
    assert metrics["schema"] == "model-eval/metrics/v1" and metrics["metric_unit"] == "fraction"
    assert metrics["inference_executed"] is False
    assert all(value is None or (finite(value) and 0 <= value <= 1) for value in metrics["metrics"].values())
    assert all(finite(metrics["metrics"][key]) for key in ("AP", "AP50"))
    assert {row["category_id"]: row["name"] for row in metrics["per_category"]} == classes
    summary = read(folder / "evaluation_summary.json")
    assert summary["state"] == "completed" and summary["task"] == "detection"
    assert len(summary["results"]) == 1 and summary["results"][0]["metrics"] == metrics
    assert Path(summary["results"][0]["bundle"]).resolve() == bundle.resolve()
    assert digest(PROJECT / "detection/evaluate.py") == latest["evaluator_sha256"] == EVALUATOR

    source_manifest_path = ROOT / "weights/source_manifest.json"
    source = read(source_manifest_path)
    assert source["repository"] == MODEL and source["revision"] == REVISION
    assert set(source["sha256"]) == {"config.json", "preprocessor_config.json", "pytorch_model.bin"}
    weight_hashes = {}
    for name, expected in source["sha256"].items():
        weight_hashes[name] = digest(ROOT / "weights" / name)
        assert weight_hashes[name] == expected
    assert weight_hashes["pytorch_model.bin"] == info["weight_sha256"] == WEIGHT
    assert info["weight_revision"] == REVISION
    assert (ROOT / "weights/pytorch_model.bin").stat().st_size == 243011543
    config = read(ROOT / "weights/config.json")
    labels = {int(key): value for key, value in config["id2label"].items()}
    assert set(labels) == set(range(91))
    assert {key: value for key, value in labels.items() if value != "N/A"} == classes
    assert config["num_queries"] == 100 and config["backbone"] == "resnet101"
    assert config["dilation"] is True and config["architectures"] == ["DetrForObjectDetection"]
    for key, expected in dict(label_slots=91, classifier_outputs=92, queries=100, confidence_threshold=0.0).items():
        if key in info:
            assert info[key] == expected
    if "category_mapping" in info:
        mapping = info["category_mapping"]
        assert len(mapping) == 80
        assert {row["category_id"]: row["coco_name"] for row in mapping} == classes
        assert all(row["label_index"] == row["category_id"] for row in mapping)

    runtime_path = ROOT / "result/runtime_validation.json"
    runtime = read(runtime_path)
    assert runtime["status"] == "passed" and runtime["model"] == MODEL
    assert runtime["tf32"] is False and runtime["annotations_sha256"] == ANNOTATIONS
    assert runtime["device_name"] == "MTT S5000"
    assert {row["image_id"] for row in runtime["cases"]} == {139, 39769, 289594}
    assert len(runtime["cases"]) == 3
    for case in runtime["cases"]:
        image = images[case["image_id"]]
        assert case["file_name"] == image["file_name"]
        assert case["image_sha256"] == digest(official_path.parents[1] / "val2017" / image["file_name"])
        assert case["logits_shape"] == [1, 100, 92] and case["boxes_shape"] == [1, 100, 4]
        assert case["input_shape"][:2] == [1, 3]
        assert 0 < case["postprocessed_predictions"] <= 100
    assert runtime["model_info"]["weight_sha256"] == WEIGHT
    assert runtime["model_info"]["weight_revision"] == REVISION

    evidence_paths = [
        latest_path, runtime_path, source_manifest_path,
        PROJECT / "detection/evaluate.py",
        *(folder / name for name in (
            "run.json", "model_info.json", "predictions.json", "forward_timings.csv",
            "inference_output.json", "evaluation_summary.json",
            "standardized_detection/annotations.json", "standardized_detection/predictions.json",
            "standardized_detection/protocol.json", "standardized_detection/metrics.json",
        )),
        ROOT / "inference.py", *sorted((ROOT / "inference").glob("*.py")),
    ]
    evidence = {str(path): digest(path) for path in evidence_paths}
    snapshot = folder / "evaluation_sources/source_sha256.json"
    if snapshot.is_file():
        for name, expected in read(snapshot).items():
            path = (snapshot.parent / name).resolve(strict=True)
            assert path.is_relative_to(snapshot.parent.resolve()) and digest(path) == expected
        evidence[str(snapshot)] = digest(snapshot)
    report = dict(
        status="passed", model=MODEL, run_dir=str(folder), images=5000, categories=80,
        ground_truth_boxes=36781, predictions=run["prediction_count"], metrics=metrics["metrics"],
        average_forward_ms_per_image=1000 * total / 5000, total_forward_seconds=total,
        official_annotation_sha256=ANNOTATIONS, evaluator_sha256=EVALUATOR,
        weight_sha256=WEIGHT, weight_revision=REVISION,
        weight_file_sha256=weight_hashes, evidence_sha256=evidence,
    )
    (folder / "delivery_audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
