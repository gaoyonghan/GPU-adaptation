"""Standardized classification bundle writer (schema v1)."""
import hashlib
import json
from pathlib import Path

SCHEMA = "model-eval/score-classification/v1"
POLICY = {
    "task": "single_label_classification", "top_k": [1, 5],
    "top5_when_classes_below_five": "not_applicable",
    "top5_when_ranking_missing": "unavailable",
    "ranking": "preserve_native_order_no_new_tie_break",
    "macro_labels": "observed_ground_truth_classes", "zero_division": 0,
    "unit": "fraction", "sample_weight": "uniform",
}


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def publish(output, annotation, predictions, metadata):
    output = Path(output)
    if output.exists():
        raise ValueError("output exists: " + str(output))
    output.mkdir(parents=True)
    write(output / "annotations.json", annotation)
    write(output / "predictions.json", predictions)
    protocol = dict(metadata, schema=SCHEMA, scoring_ready=True, evaluation=POLICY,
                    completed_sample_ids=sorted(r["sample_id"] for r in annotation["samples"]),
                    prediction_count=len(predictions),
                    artifact_sha256={n: file_hash(output / n) for n in ("annotations.json", "predictions.json")})
    write(output / "protocol.json", protocol)
    return protocol
