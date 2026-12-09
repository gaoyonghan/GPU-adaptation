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
        "model": "Wvolf/ViT_Deepfake_Detection",
        "dataset": {
            "id": "140k-real-and-fake-faces",
            "scope": "test split; two Parquet shards",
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
            "Dataset labels mapped by class name to the model binary label order.",
            "The source generator metadata covers Real and StyleGAN; it does not represent all deepfake methods.",
            "Overlap between the model training data and this 140k-real-and-fake-faces test split has not been audited.",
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
    # Supplement the common classification protocol with binary ranking metrics.
    from sklearn.metrics import roc_auc_score, average_precision_score, classification_report, confusion_matrix
    native = [json.loads(line) for line in (run_dir / "predictions.jsonl").read_text().splitlines()]
    y = [row["ground_truth_id"] for row in native]
    p_fake = [next(item["score"] for item in row["topk"] if item["id"] == 1) for row in native]
    pred = [row["topk"][0]["id"] for row in native]
    both = len(set(y)) == 2
    scorer.write(run_dir / "binary_metrics.json", {
        "positive_class": "Fake", "positive_id": 1, "threshold": "two-class softmax argmax; ties follow class ID order (Real first)",
        "roc_auc": float(roc_auc_score(y, p_fake)) if both else None,
        "average_precision_fake": float(average_precision_score(y, p_fake)) if both else None,
        "ranking_metric_status": "computed" if both else "undefined_single_ground_truth_class",
        "confusion_matrix_order": ["Real", "Fake"],
        "confusion_matrix": confusion_matrix(y,pred,labels=[0,1]).tolist(),
        "classification_report": classification_report(y,pred,labels=[0,1],target_names=["Real","Fake"],output_dict=True,zero_division=0),
    })
    return scorer.read(bundle / "metrics.json")
