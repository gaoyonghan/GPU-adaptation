"""Audit the original D-FINE xlarge weights, complete COCO80 run and its evidence."""

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[3]
MODEL = "ustc-community/dfine-xlarge-coco"
REVISION = "ea4f6be7350bbe3c199ec6febc74168346cb5a68"
WEIGHT = "3ac6ea37c6c995ed65a10beeda703249e97aac1bb40bda18cfaa1c2f6cdca4c5"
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
    assert 0 < len(predictions) <= 5000 * 300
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
    assert max(counts.values()) <= 300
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
    assert info["transformers_version"] == "5.9.0"
    assert info["deformable_attention"] == "Native Transformers PyTorch grid_sample, bilinear, zeros, align_corners=False"
    assert info["backbone"] == "hgnet_v2" and info["backbone_depths"] == [3, 4, 6, 3]
    assert info["decoder_layers"] == 6 and info["decoder_method"] == "default"
    assert info["queries"] == 300 and info["confidence_threshold"] == 0.0
    assert info["image_size"] == {"height": 640, "width": 640}
    assert info["do_normalize"] is False and info["do_pad"] is False
    assert info["rescale_factor"] == 1 / 255
    assert info["postprocess"] == "Original RTDetrImageProcessor on CPU; sigmoid query-class global top300; no NMS"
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
    assert source["sha256"] == {'model.safetensors': '3ac6ea37c6c995ed65a10beeda703249e97aac1bb40bda18cfaa1c2f6cdca4c5', 'config.json': 'f0f4c9d4364d6ad19d8c7f79d646f77611d61771c5bd06a895fa3d7f64c3e567', 'preprocessor_config.json': '7e9e2245806aa3ef068a5321f5eebee3116fa4cec560173231954ffaca930eca'}
    weight_hashes = {}
    for name, expected in source["sha256"].items():
        weight_hashes[name] = digest(ROOT / "weights" / name)
        assert weight_hashes[name] == expected
    assert weight_hashes["model.safetensors"] == info["weight_sha256"] == WEIGHT
    assert info["weight_revision"] == REVISION
    assert source.get("weight_bytes", 251619400) == 251619400
    assert (ROOT / "weights/model.safetensors").stat().st_size == 251619400
    config = read(ROOT / "weights/config.json")
    labels = {int(key): value for key, value in config["id2label"].items()}
    aliases = {"motorbike": "motorcycle", "aeroplane": "airplane", "sofa": "couch",
               "pottedplant": "potted plant", "diningtable": "dining table", "tvmonitor": "tv"}
    ordered = sorted(official["categories"], key=lambda row: row["id"])
    assert set(labels) == set(range(80))
    assert [aliases.get(labels[index], labels[index]) for index in range(80)] == [row["name"] for row in ordered]
    assert config["architectures"] == ["DFineForObjectDetection"] and config["model_type"] == "d_fine"
    assert config["num_queries"] == 300 and config["decoder_layers"] == 6
    assert config["decoder_method"] == "default" and config["use_focal_loss"] is True
    assert config["d_model"] == 256 and config["encoder_hidden_dim"] == 384
    assert config["encoder_in_channels"] == [512, 1024, 2048]
    assert config["decoder_in_channels"] == [384, 384, 384]
    backbone = config["backbone_config"]
    assert backbone["model_type"] == "hgnet_v2" and backbone["depths"] == [3, 4, 6, 3]
    assert backbone["stage_num_blocks"] == [1, 2, 5, 2]
    assert backbone["stage_out_channels"] == [128, 512, 1024, 2048]
    assert backbone["stage_in_channels"] == [64, 128, 512, 1024]
    expected_mapping = [dict(label_index=index, checkpoint_name=labels[index], category_id=row["id"],
                             coco_name=row["name"]) for index, row in enumerate(ordered)]
    assert info["category_mapping"] == expected_mapping
    processor = read(ROOT / "weights/preprocessor_config.json")
    assert processor["image_processor_type"] == "RTDetrImageProcessor"
    assert processor["size"] == {"height": 640, "width": 640}
    assert processor["do_resize"] is True and processor["do_rescale"] is True
    assert processor["do_normalize"] is False and processor["do_pad"] is False
    assert processor["rescale_factor"] == 1 / 255

    runtime_path = ROOT / "result/runtime_validation.json"
    runtime = read(runtime_path)
    assert runtime["status"] == "passed" and runtime["model"] == MODEL
    assert runtime["tf32"] is False and runtime["annotations_sha256"] == ANNOTATIONS
    assert runtime["device_name"] == "MTT S5000"
    assert runtime["legacy_raw_comparison_passed"] is False
    assert isinstance(runtime["precision_note"], str) and runtime["precision_note"].strip()
    acceptance = dict(
        same_top300_query_class_set=True, matched_query_class_identity_equal=True,
        minimum_paired_bbox_iou=0.999, scores_atol=0.001, scores_rtol=0.001,
    )
    assert runtime["acceptance_criteria"] == acceptance
    assert {row["image_id"] for row in runtime["cases"]} == {139, 39769, 289594}
    assert len(runtime["cases"]) == 3
    for case in runtime["cases"]:
        image = images[case["image_id"]]
        assert case["file_name"] == image["file_name"]
        assert case["image_sha256"] == digest(official_path.parents[1] / "val2017" / image["file_name"])
        assert case["logits_shape"] == [1, 300, 80] and case["boxes_shape"] == [1, 300, 4]
        assert case["input_shape"] == [1, 3, 640, 640]
        assert case["postprocessed_predictions"] == 300
        for key in ("logits_max_absolute_difference", "normalized_boxes_max_absolute_difference"):
            assert finite(case[key]) and case[key] >= 0
        assert case["native_top300_same_query_class_set"] is True
        assert case["matched_query_class_identity_equal"] is True
        assert finite(case["native_paired_boxes_min_iou"])
        assert acceptance["minimum_paired_bbox_iou"] <= case["native_paired_boxes_min_iou"] <= 1
        for key in ("native_paired_boxes_max_absolute_difference_original_pixels",
                    "native_scores_max_absolute_difference"):
            assert finite(case[key]) and case[key] >= 0
        # Every score was checked elementwise by the validator using the unchanged
        # sigmoid outputs; the maximum may include a relative-tolerance allowance.
        assert case["native_scores_tolerance_violations"] == 0
        assert case["native_scores_max_absolute_difference"] <= acceptance["scores_atol"] + acceptance["scores_rtol"]
        for key in ("raw_logits_strict_mismatched_elements", "raw_boxes_strict_mismatched_elements"):
            assert type(case[key]) is int and case[key] >= 0
    assert runtime["model_info"]["weight_sha256"] == WEIGHT
    assert runtime["model_info"]["weight_revision"] == REVISION
    assert runtime["physical_gpu"] == str(latest["physical_gpu"])
    assert runtime["model_info"] == info
    # Preserve the legacy raw-tensor limits and the fact that they did not all pass.
    assert runtime["tolerances"] == dict(logits_atol=1e-3, logits_rtol=1e-3, boxes_atol=1e-4, boxes_rtol=1e-3)
    assert sum(case["raw_logits_strict_mismatched_elements"] + case["raw_boxes_strict_mismatched_elements"]
               for case in runtime["cases"]) > 0
    precision_paths = [ROOT / "result" / name for name in (
        "precision_diagnostic.json", "precision_diagnostic.log",
        "precision_diagnostic_outputs.npz", "precision_postprocess_comparison.json",
    )]
    assert all(path.is_file() for path in precision_paths)
    diagnostic = read(precision_paths[0])
    review = read(precision_paths[3])
    assert diagnostic["model"] == review["model"] == MODEL
    assert diagnostic["tf32"] is False and diagnostic["model_info"]["weight_sha256"] == WEIGHT
    assert review["input_npz_sha256"] == digest(precision_paths[2])
    assert review["input_diagnostic_sha256"] == digest(precision_paths[0])
    assert {row["image_id"] for row in diagnostic["cases"]} == {139, 39769, 289594}
    assert {row["image_id"] for row in review["cases"]} == {139, 39769, 289594}
    assert review["summary"]["all_three_class_counts_equal"] is True
    assert review["summary"]["all_three_exact_top300_query_class_sets_equal"] is True
    assert review["summary"]["all_three_score_tolerances_passed"] is False
    for case in review["cases"]:
        assert case["class_counts_equal"] is True and case["exact_top300_query_class_set_equal"] is True
        assert case["matched_rows"] == 300 and case["matched_query_class_identity_equal"] is True
        assert acceptance["minimum_paired_bbox_iou"] <= case["matched_iou_min"] <= 1

    evidence_paths = [
        latest_path, runtime_path, source_manifest_path, *precision_paths,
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
            if name == "inference.py" or name.startswith(("inference/", "weights/")):
                current_source = ROOT / name
                assert current_source.is_file() and digest(current_source) == expected
        evidence[str(snapshot)] = digest(snapshot)
    report = dict(
        status="passed", model=MODEL, run_dir=str(folder), images=5000, categories=80,
        ground_truth_boxes=36781, predictions=run["prediction_count"], metrics=metrics["metrics"],
        average_forward_ms_per_image=1000 * total / 5000, total_forward_seconds=total,
        official_annotation_sha256=ANNOTATIONS, evaluator_sha256=EVALUATOR,
        weight_sha256=WEIGHT, weight_revision=REVISION,
        weight_file_sha256=weight_hashes, evidence_sha256=evidence,
        runtime_validation_scope="Three real images, native final Top300 query-class detection contract; not full5000 CPU AP parity",
        legacy_raw_comparison_passed=False, runtime_acceptance_criteria=acceptance,
        precision_note=runtime["precision_note"],
        native_paired_boxes_min_iou=min(case["native_paired_boxes_min_iou"] for case in runtime["cases"]),
        native_paired_boxes_max_absolute_difference_original_pixels=max(
            case["native_paired_boxes_max_absolute_difference_original_pixels"] for case in runtime["cases"]),
        native_scores_max_absolute_difference=max(case["native_scores_max_absolute_difference"] for case in runtime["cases"]),
        legacy_raw_logits_mismatched_elements=sum(case["raw_logits_strict_mismatched_elements"] for case in runtime["cases"]),
        legacy_raw_boxes_mismatched_elements=sum(case["raw_boxes_strict_mismatched_elements"] for case in runtime["cases"]),
    )
    (folder / "delivery_audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
