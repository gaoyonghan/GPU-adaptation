import importlib.util
import json
from pathlib import Path
import subprocess
import sys


def score_run(run_dir, dataset, config, project_dir, native_execution):
    """Convert native predictions and call the project's classification scorer."""
    entry = Path(project_dir) / "classification/evaluate.py"
    spec = importlib.util.spec_from_file_location("project_classification_scoring", entry)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)

    bundle = run_dir / "standardized_classification"
    bundle.mkdir()
    annotations = {
        "categories": [
            {"id": idx, "name": config.id2label[idx], "synset": dataset.synsets[idx]}
            for idx in range(config.num_labels)
        ],
        "samples": [{"sample_id": name, "label": target} for name, target in dataset.samples],
    }
    predictions = []
    with (run_dir / "predictions.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            native = json.loads(line)
            ranked = native["top5"]
            predictions.append({
                "sample_id": native["image"],
                "prediction": ranked[0]["id"],
                "topk": [item["id"] for item in ranked],
                "scores": [item["score"] for item in ranked],
            })
    scorer.write(bundle / "annotations.json", annotations)
    scorer.write(bundle / "predictions.json", predictions)
    scorer.write(bundle / "protocol.json", {
        "schema": scorer.SCHEMA,
        "evaluation": scorer.POLICY,
        "scoring_ready": True,
        "model": "microsoft/swin-base-patch4-window7-224-in22k",
        "dataset": {
            "id": "ILSVRC/imagenet-1k",
            "split": "validation",
            "ground_truth_manifest": str(dataset.image_dir.parent / "hf_labels.csv"),
        },
        "artifact_sha256": {
            name: scorer.file_hash(bundle / name)
            for name in ("annotations.json", "predictions.json")
        },
        "completed_sample_ids": [row["sample_id"] for row in predictions],
        "prediction_count": len(predictions),
        "native_execution": [native_execution],
        "qualification": "ImageNet-1K subset projection of native 21,841-class logits using Microsoft official map22kto1k.txt; exclude ambiguous ImageNet-1K class 850 (teddy bear), 999 classes evaluated; not full IN22K evaluation.",
    })
    # Validate the converted predictions against the original manifest before scoring.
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
