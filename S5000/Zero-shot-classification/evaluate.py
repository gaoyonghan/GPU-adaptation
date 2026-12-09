#!/usr/bin/env python3
"""Score one completed zero-shot classification run."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

TASK_ROOT = Path(__file__).resolve().parent
CONTRIBUTOR = TASK_ROOT / "zhangqiao"


SCHEMA = "model-eval/score-classification/v1"


POLICY = {
    "task": "single_label_classification", "top_k": [1],
    "ranking": "preserve_native_order_no_new_tie_break",
    "macro_labels": "observed_ground_truth_classes", "zero_division": 0,
    "unit": "fraction", "sample_weight": "uniform",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def validate_predictions(rows, categories):
    require(isinstance(rows, list) and rows, "empty or invalid prediction list")
    ids = set()
    for row in rows:
        sid = row.get("sample_id")
        require(isinstance(sid, str) and sid and sid not in ids, "invalid/duplicate prediction sample_id")
        ids.add(sid)
        pred = row.get("prediction")
        require(integer(pred) and pred in categories, "prediction outside declared class space")
        ranked = row.get("topk")
        require(isinstance(ranked, list) and ranked and ranked[0] == pred, "topk must start with native prediction")
        require(all(integer(v) and v in categories for v in ranked) and len(set(ranked)) == len(ranked), "invalid/repeated topk classes")
        scores = row.get("scores")
        if scores is not None:
            require(isinstance(scores, list) and len(scores) == len(ranked), "scores must align with topk")
            require(all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in scores), "nonfinite scores")
            require(all(a >= b for a, b in zip(scores, scores[1:])), "scores disagree with native ranking")
    return ids


def validate_annotation(annotation):
    require(isinstance(annotation, dict), "annotation must be an object")
    cats = annotation.get("categories")
    require(isinstance(cats, list) and cats, "full declared category space required")
    cat_ids = [r.get("id") for r in cats]
    require(all(integer(v) and v >= 0 for v in cat_ids) and len(set(cat_ids)) == len(cat_ids), "invalid/duplicate categories")
    require(all(isinstance(c.get("name"), str) and c["name"] for c in cats), "category names required")
    category_ids = set(cat_ids)
    samples = annotation.get("samples")
    require(isinstance(samples, list) and samples, "empty selected GT scope")
    ids = set()
    for row in samples:
        sid = row.get("sample_id")
        require(isinstance(sid, str) and sid and sid not in ids, "invalid/duplicate GT sample_id")
        ids.add(sid)
        require(integer(row.get("label")) and row["label"] in category_ids, "GT label outside declared classes")
    return ids, set(cat_ids)


def load_bundle(bundle):
    bundle = Path(bundle)
    p = read(bundle / "protocol.json")
    require(p.get("schema") == SCHEMA and p.get("evaluation") == POLICY, "classification scoring protocol mismatch")
    require(p.get("scoring_ready") is True, "classification bundle not ready")
    annotation, predictions = read(bundle / "annotations.json"), read(bundle / "predictions.json")
    ids, categories = validate_annotation(annotation)
    require(validate_predictions(predictions, categories) == ids, "prediction/GT coverage mismatch")
    completed = p.get("completed_sample_ids", [])
    require(len(completed) == len(ids) and set(completed) == ids, "completed sample coverage mismatch")
    require(p.get("prediction_count") == len(predictions), "prediction count mismatch")
    return annotation, predictions, p


def score_predictions(annotation, predictions, protocol):
    lookup = {row["sample_id"]: row for row in predictions}
    samples = annotation["samples"]
    ordered = [lookup[row["sample_id"]] for row in samples]
    top1 = sum(row["label"] == pred["prediction"] for row, pred in zip(samples, ordered)) / len(samples)
    result = {"schema": "model-eval/metrics/v1", "task": "zero_shot_image_classification",
              "model": protocol.get("model"), "dataset": protocol.get("dataset"),
              "metric_unit": "fraction", "primary_metric_names": ["top1_accuracy"],
              "metrics": {"top1_accuracy": top1},
              "metric_status": {"top1_accuracy": "computed"},
              "scope": {"images": len(samples), "categories": len(annotation["categories"])},
              "qualification": protocol.get("qualification"), "acceptance_assessed": False,
              "inference_executed": False}
    return result


TIMING_KEYS = (
    "mean_forward_ms_per_image",
    "forward_seconds",
    "timing_scope",
    "mean_image_feature_pipeline_ms_per_image",
)


MACRO_DATASETS = {"chinese", "wds", "crc"}


def score_subsets(metrics, annotation, predictions, timing):
    subsets = timing["subsets"]
    labels = {row["sample_id"]: row["label"] for row in annotation["samples"]}
    counts = Counter()
    correct = Counter()
    for row in predictions:
        sample = row["sample_id"]
        subset = sample.split(":", 1)[0]
        counts[subset] += 1
        correct[subset] += labels[sample] == row["prediction"]
    require(counts.keys() == subsets.keys(), "Unexpected evaluated subset names")
    metrics["subsets"] = {}
    for name, info in subsets.items():
        require(counts[name] == info["samples"], f"Incomplete subset coverage: {name}")
        metrics["subsets"][name] = dict(info, top1_accuracy=correct[name] / counts[name])
    if timing["dataset"]["name"] in MACRO_DATASETS:
        overall = metrics["metrics"]
        overall["micro_top1_accuracy"] = overall["top1_accuracy"]
        overall["top1_accuracy"] = sum(
            subset["top1_accuracy"] for subset in metrics["subsets"].values()
        ) / len(subsets)


def score_run(run):
    manifest = read(run / "inference_output.json")
    require(manifest.get("state") == "completed", "Inference did not complete")
    metadata = run / "run_metadata.json"
    if metadata.is_file():
        timing = read(metadata)
        require(timing.get("state") == "completed", "Incomplete run metadata")
        bundle = run / "scoring"
        for name in ("annotations.json", "predictions.json", "protocol.json"):
            checksum = hashlib.sha256((bundle / name).read_bytes()).hexdigest()
            require(checksum == timing["scoring_sha256"][name], f"Scoring input checksum mismatch: {name}")
    else:
        require(manifest.get("bundles") == ["standardized_classification"],
                "Unsupported zero-shot scoring bundle")
        timing = read(run / "inference_summary.json")
        bundle = run / "standardized_classification"

    annotation, predictions, protocol = load_bundle(bundle)
    metrics = score_predictions(annotation, predictions, protocol)
    require(metrics["scope"]["images"] == timing["sample_count"], "Unexpected scored image count")
    metrics.update({name: timing[name] for name in TIMING_KEYS if timing.get(name) is not None})
    if timing.get("subsets"):
        score_subsets(metrics, annotation, predictions, timing)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--label-index", type=Path)
    args = parser.parse_args()
    candidates = [args.run_dir, TASK_ROOT.parent / args.run_dir, TASK_ROOT / args.run_dir]
    run = next((path.resolve() for path in candidates if path.is_dir()), None)
    if run is None or run.parent.name != "result":
        parser.error("--run-dir must identify a completed run in a model result directory")
    model = run.parent.parent
    if not (model / "model_config.json").is_file():
        parser.error("--run-dir is missing its model configuration")
    if model.parent == CONTRIBUTOR / "models":
        metrics = score_run(run)
        write(run / "metrics.json", metrics)
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        return 0
    if model.parent == TASK_ROOT / "zhoujianjie/models":
        sys.path.insert(0, str(TASK_ROOT / "zhoujianjie"))
        from shared.handoff_runtime import evaluate_run

        print(json.dumps(evaluate_run(model, run), ensure_ascii=False, indent=2))
        return 0
    parser.error("--run-dir has no supported zero-shot scorer")


if __name__ == "__main__":
    raise SystemExit(main())
