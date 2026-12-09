import importlib.util
import json
from pathlib import Path
import subprocess
import sys


def score_run(run_dir, dataset, config, project_dir, native_execution):
    """Use the existing public classification evaluator and its protocol."""
    entry = Path(project_dir) / "classification/evaluate.py"
    spec = importlib.util.spec_from_file_location("project_classification_scoring", entry)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)

    bundle = run_dir / "standardized_classification"
    bundle.mkdir()
    annotation = {
        "categories": [
            {"id": idx, "name": config.id2label[idx]}
            for idx in range(config.num_labels)
        ],
        "samples": [
            {"sample_id": sample_id, "label": target}
            for sample_id, target in dataset.samples
        ],
    }
    predictions = []
    with (run_dir / "predictions.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            native = json.loads(line)
            ranked = native["topk"]
            predictions.append({
                "sample_id": native["image"],
                "prediction": ranked[0]["id"],
                "topk": [item["id"] for item in ranked],
                "scores": [item["score"] for item in ranked],
            })
    scorer.write(bundle / "annotations.json", annotation)
    scorer.write(bundle / "predictions.json", predictions)
    scorer.write(bundle / "protocol.json", {
        "schema": scorer.SCHEMA,
        "evaluation": scorer.POLICY,
        "scoring_ready": True,
        "model": "prithivMLmods/Food-101-93M",
        "dataset": {
            "id": "ethz/food101",
            "scope": "selected rows from Food-101 validation Parquet shards",
            "split": "validation",
            "sources": dataset.sources,
            "label_mapping": dataset.mapping,
        },
        "artifact_sha256": {
            name: scorer.file_hash(bundle / name)
            for name in ("annotations.json", "predictions.json")
        },
        "completed_sample_ids": [row["sample_id"] for row in predictions],
        "prediction_count": len(predictions),
        "native_execution": [native_execution],
        "qualification": dataset.mapping["qualification"],
        "limitations": [
            "All 101 source labels map by exact class name; all model classes retained.",
            "Validation contains 250 samples per class, while the model-card report lists 750 per class; protocols differ.",
            "Overlap with the checkpoint training data has not been independently audited.",
        ],
    })
    scorer.load_bundle(bundle)
    scorer.write(run_dir / "inference_output.json", {
        "state": "completed",
        "task": "classification",
        "bundles": ["standardized_classification"],
    })
    subprocess.run(
        [sys.executable, "-I", "-B", str(entry), "--run-dir", str(run_dir)],
        check=True,
    )
    return scorer.read(bundle / "metrics.json")
