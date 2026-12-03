"""Audit the original Qualcomm YOLOX-S FP32 graph, complete COCO80 run and its evidence."""

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[3]
MODEL = "qualcomm/Yolo-X"
REVISION = "ee194743da0c674a9bc7b053b5eff4f4e01ff4a9"
RELEASE = "0.67.0"
WEIGHT = "4b2ed609fe0149b98e13ac0540a45dd295ff27c2e875cd72737819e59a665a19"
EXTERNAL_DATA = "ad547cab56fc4945295bea8e583f463af6f7b395f2c7de44284effcff774f40c"
ARCHIVE = "e15eee8f705124697ecacdc7de42ff790c6f76ed71328897008389d120e79682"
ASSET_ROOT = "yolox-onnx-float/"
EXPECTED_FILES = {
    ASSET_ROOT + "labels.txt": "bd17f1ee35d5f3c862a4894605855abbb9dda4b0621fdb0ac4c2c8c7bb7e730a",
    ASSET_ROOT + "metadata.json": "a550a01b78548903780e39899e87a0642cb38e8e131e6813346b500dfaf2faad",
    ASSET_ROOT + "yolox_onnx/yolox.data": EXTERNAL_DATA,
    ASSET_ROOT + "yolox_onnx/yolox.onnx": WEIGHT,
}
EXPECTED_BYTES = {
    ASSET_ROOT + "labels.txt": 621, ASSET_ROOT + "metadata.json": 1714,
    ASSET_ROOT + "yolox_onnx/yolox.data": 35936000,
    ASSET_ROOT + "yolox_onnx/yolox.onnx": 836875,
}
EXPECTED_BACKEND = "Original Qualcomm ONNX nodes and external initializer tensors executed with PyTorch/MUSA; not Qualcomm QNN or ONNX Runtime MUSA EP"
EXPECTED_OPS = {
    'Mul': 78, 'Slice': 4, 'Concat': 20, 'Conv': 83, 'Sigmoid': 80,
    'Add': 9, 'MaxPool': 3, 'Resize': 2, 'Reshape': 6, 'Transpose': 2,
    'Split': 2, 'Exp': 1, 'Sub': 1, 'ReduceMax': 1, 'ArgMax': 1,
    'Squeeze': 1, 'Cast': 1,
}
EXPECTED_OUTPUT_SHAPES = dict(boxes=[1,8400,4], scores=[1,8400], class_idx=[1,8400])
EXPECTED_MATCHING = (
    'Raw outputs preserve all 8400 anchor positions; boxes and scores are compared '
    'elementwise. Labels must agree at every anchor with either backend score >=0.001; '
    'label changes below both score thresholds are recorded separately. Native CPU '
    'class-aware NMS/coordinate decoding is then compared with equal counts per COCO '
    'class and Hungarian matching within each class, minimizing original-pixel box '
    'L1/max(image_height,image_width) + absolute score difference. No cross-class '
    'matches, omitted decoded detections or tolerance widening.'
)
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
    assert 0 < len(predictions) <= 5000 * 8400
    assert len(predictions) == run["prediction_count"] == protocol["prediction_count"]
    counts = {image_id: 0 for image_id in image_ids}
    for row in predictions:
        assert set(row) == {"image_id", "category_id", "bbox", "score"}
        assert type(row["image_id"]) is int and row["image_id"] in images
        assert type(row["category_id"]) is int and row["category_id"] in classes
        assert finite(row["score"]) and 0.001 <= row["score"] <= 1
        box = row["bbox"]
        assert isinstance(box, list) and len(box) == 4 and all(map(finite, box))
        assert box[2] > 0 and box[3] > 0
        counts[row["image_id"]] += 1
    assert max(counts.values()) <= 8400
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
    assert info["execution_backend"] == EXPECTED_BACKEND
    assert info["release"] == RELEASE
    assert info["variant"] == "Universal ONNX float, YOLOX Small"
    assert info["image_size"] == [640, 640]
    assert info["input_color"] == "RGB" and info["input_range"] == [0, 1]
    assert info["preprocessing"] == "QAI0.67.0 CocoDataset: PILToTensor float /255, CPU torch bilinear resize align_corners=False antialias=False, floor dimensions, centered zero padding"
    assert info["nms_confidence"] == 0.001 and info["nms_iou"] == 0.7
    assert info["nms_device"] == "cpu" and info["nms_class_aware"] is True
    assert info["nms_max_detections"] is None
    assert info["confidence_policy"] == "Task unified AP threshold0.001; official QAI evaluator default0.25 and app default0.45 are not used"
    assert info["native_output_score"] == "Objectness sigmoid multiplied by maximum class sigmoid, computed in original graph"
    assert info["coordinate_restore"] == "Subtract centered integer left/top padding, divide original aspect-ratio scale; native asymmetric boundary clamp"
    graph = info["graph_summary"]
    assert graph["model_sha256"] == WEIGHT and graph["external_data_sha256"] == EXTERNAL_DATA
    assert graph["model_bytes"] == 836875 and graph["external_data_bytes"] == 35936000
    assert graph["nodes"] == 295 and graph["initializers"] == 190 and graph["external_data_initializers"] == 102
    assert graph["opset"] == 21 and graph["ir_version"] == 10
    assert graph["initializer_dtype_counts"] == dict(float32=171, int64=19)
    assert graph["input_name"] == "image" and graph["input_shape"] == [1, 3, 640, 640]
    assert graph["input_dtype"] == "float32"
    assert graph["outputs"] == {name: dict(shape=shape, dtype="uint8" if name == "class_idx" else "float32")
                                for name, shape in EXPECTED_OUTPUT_SHAPES.items()}
    assert graph["op_counts"] == EXPECTED_OPS and sum(graph["op_counts"].values()) == 295
    assert graph["execution"] == "Original ONNX node order and initializer tensors evaluated using PyTorch on the input device; no runtime CPU fallback"
    assert graph["argmax_tie_rule"] == "Original select_last_index=0 chooses the lowest original class index on ties"
    assert type(graph["floating_initializer_elements"]) is int and graph["floating_initializer_elements"] > 0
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
    assert source["sha256"] == EXPECTED_FILES
    assert source["release"] == RELEASE and source["variant"] == info["variant"]
    assert source["archive_sha256"] == info["source_archive_sha256"] == ARCHIVE
    assert source["archive_bytes"] == 33419869 and source["file_bytes"] == EXPECTED_BYTES
    assert source["source_artifact"] == info["source_artifact"] == "https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/yolox/releases/v0.67.0/yolox-onnx-float.zip"
    weight_hashes = {}
    for name, expected in EXPECTED_FILES.items():
        path = ROOT / "weights" / name
        weight_hashes[name] = digest(path)
        assert weight_hashes[name] == expected and path.stat().st_size == EXPECTED_BYTES[name]
    assert info["weight_sha256"] == WEIGHT and info["external_data_sha256"] == EXTERNAL_DATA
    assert info["weight_revision"] == REVISION
    asset = ROOT / "weights/yolox-onnx-float"
    ordered_categories = sorted(official["categories"], key=lambda row: row["id"])
    assert (asset / "labels.txt").read_text().splitlines() == [row["name"] for row in ordered_categories]
    metadata = read(asset / "metadata.json")
    assert metadata["model_id"] == "yolox" and metadata["runtime"] == "RUNTIME_ONNX"
    assert metadata["precision"] == "PRECISION_FLOAT"
    interface = metadata["model_files"]
    assert len(interface) == 1 and interface[0]["filename"] == "yolox_onnx/yolox.onnx"
    inputs, outputs = interface[0]["inputs"], interface[0]["outputs"]
    assert len(inputs) == 1 and inputs[0]["name"] == "image" and inputs[0]["shape"] == [1,3,640,640]
    assert inputs[0]["dtype"] == "DTYPE_FLOAT32" and inputs[0]["image_metadata"]["color_format"] == "COLOR_FORMAT_RGB"
    assert inputs[0]["value_range"] == dict(double_r=dict(min=0.0,max=1.0))
    assert {row["name"]: row["shape"] for row in outputs} == EXPECTED_OUTPUT_SHAPES
    assert {row["name"]: row["dtype"] for row in outputs} == dict(boxes="DTYPE_FLOAT32",scores="DTYPE_FLOAT32",class_idx="DTYPE_UINT8")
    assert info["category_mapping"] == [
        dict(label_index=index, checkpoint_name=row["name"], category_id=row["id"], coco_name=row["name"])
        for index, row in enumerate(ordered_categories)
    ]

    runtime_path = ROOT / "result/runtime_validation.json"
    runtime = read(runtime_path)
    assert runtime["status"] == "passed" and runtime["model"] == MODEL
    assert runtime["tf32"] is False and runtime["annotations_sha256"] == ANNOTATIONS
    assert runtime["physical_gpu"] == "4" and latest["physical_gpu"] == 4
    assert runtime["device_name"] == "MTT S5000"
    assert runtime["weight_files_sha256"] == {"yolox.onnx": WEIGHT, "yolox.data": EXTERNAL_DATA}
    assert runtime["onnx"] == info["onnx_version"]
    assert runtime["onnxruntime"] == info["onnxruntime_cpu_reference_version"]
    assert runtime["ort_providers"] == ["CPUExecutionProvider"] and runtime["ort_input_name"] == "image"
    assert runtime["ort_output_names"] == ["boxes", "scores", "class_idx"]
    assert runtime["matching_method"] == EXPECTED_MATCHING
    assert runtime["active_anchor_score_threshold"] == 0.001
    assert runtime["tolerances"] == dict(
        raw_boxes_atol_input_pixels=0.05, raw_boxes_rtol=1e-4,
        scores_atol=1e-4, scores_rtol=1e-3,
        final_boxes_atol_original_pixels=0.1, final_boxes_rtol=1e-4,
    )
    assert {row["image_id"] for row in runtime["cases"]} == {139,39769,289594}
    assert len(runtime["cases"]) == 3
    for case in runtime["cases"]:
        image = images[case["image_id"]]
        assert case["status"] == "passed" and case["file_name"] == image["file_name"]
        assert case["image_sha256"] == digest(official_path.parents[1] / "val2017" / image["file_name"])
        assert case["input_shape"] == [1,3,640,640] and case["output_shapes"] == EXPECTED_OUTPUT_SHAPES
        assert set(case["decoded_predictions"]) == {"onnxruntime_cpu","torch_cpu","musa"}
        assert all(type(value) is int and 0 <= value <= 8400 for value in case["decoded_predictions"].values())
        assert len(case["raw_comparisons"]) == len(case["final_comparisons"]) == 2
        assert {row["candidate"] for row in case["raw_comparisons"]} == {"PyTorch CPU FP32","MUSA FP32"}
        assert {row["candidate"] for row in case["final_comparisons"]} == {"PyTorch CPU FP32","MUSA FP32"}
        for comparison in case["raw_comparisons"]:
            assert comparison["status"] == "passed" and comparison["reference"] == "ONNX Runtime CPU FP32"
            assert comparison["anchors"] == 8400 and comparison["active_label_mismatches"] == 0
            for key in ("active_anchor_union","reference_active_anchors","candidate_active_anchors","below_threshold_label_changes","active_threshold_crossings"):
                assert type(comparison[key]) is int and 0 <= comparison[key] <= 8400
            assert comparison["active_anchor_union"] >= max(comparison["reference_active_anchors"],comparison["candidate_active_anchors"])
            for count_key, indices_key in (("below_threshold_label_changes","below_threshold_changed_anchor_indices"),
                                           ("active_threshold_crossings","threshold_crossing_anchor_indices")):
                indices = comparison[indices_key]
                assert len(indices) == len(set(indices)) == comparison[count_key]
                assert all(type(index) is int and 0 <= index < 8400 for index in indices)
            for key in ("boxes_max_absolute_difference_input_pixels","scores_max_absolute_difference"):
                assert finite(comparison[key]) and comparison[key] >= 0
            assert comparison["scores_max_absolute_difference"] <= 0.001100000001
        for comparison in case["final_comparisons"]:
            assert comparison["status"] == "passed" and comparison["reference"] == "ONNX Runtime CPU FP32"
            expected_counts, actual_counts = comparison["reference_class_counts"], comparison["candidate_class_counts"]
            assert expected_counts == actual_counts and set(expected_counts) == {str(category) for category in classes}
            assert all(type(value) is int and value >= 0 for value in expected_counts.values())
            count = sum(expected_counts.values())
            assert comparison["reference_predictions"] == comparison["candidate_predictions"] == count
            backend = "torch_cpu" if comparison["candidate"] == "PyTorch CPU FP32" else "musa"
            assert count == case["decoded_predictions"]["onnxruntime_cpu"] == case["decoded_predictions"][backend]
            assert sorted(comparison["matched_candidate_indices"]) == list(range(count))
            assert comparison["all_classes_equal"] is True
            for key in ("boxes_max_absolute_difference_original_pixels","scores_max_absolute_difference","mean_matching_cost"):
                assert finite(comparison[key]) and comparison[key] >= 0
            assert comparison["scores_max_absolute_difference"] <= 0.001100000001
    assert runtime["model_info"] == info
    assert runtime["cpu_model_info"]["weight_sha256"] == WEIGHT
    assert runtime["cpu_model_info"]["external_data_sha256"] == EXTERNAL_DATA
    assert runtime["cpu_model_info"]["weight_revision"] == REVISION
    assert runtime["cpu_model_info"]["device"] == "cpu" and runtime["cpu_model_info"]["dtype"] == "float32"
    assert runtime["cpu_model_info"]["graph_summary"]["model_sha256"] == WEIGHT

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
            current_source = ROOT / name
            if name.startswith(("inference/", "weights/")) or name == "inference.py":
                assert current_source.is_file() and digest(current_source) == expected
        evidence[str(snapshot)] = digest(snapshot)
    report = dict(
        status="passed", model=MODEL, run_dir=str(folder), images=5000, categories=80,
        ground_truth_boxes=36781, predictions=run["prediction_count"], metrics=metrics["metrics"],
        average_forward_ms_per_image=1000 * total / 5000, total_forward_seconds=total,
        official_annotation_sha256=ANNOTATIONS, evaluator_sha256=EVALUATOR,
        weight_sha256=WEIGHT, external_data_sha256=EXTERNAL_DATA, source_archive_sha256=ARCHIVE,
        weight_revision=REVISION, release=RELEASE,
        weight_file_sha256=weight_hashes, execution_backend=EXPECTED_BACKEND,
        graph_summary=graph, maximum_output_rows_per_image=8400, evidence_sha256=evidence,
    )
    (folder / "delivery_audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
