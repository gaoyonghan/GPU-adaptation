import importlib.util
import json
from pathlib import Path
import subprocess
import sys


def score_run(run_dir, dataset, config, project_dir, native_execution):
    entry = Path(project_dir) / "classification/evaluate.py"
    spec = importlib.util.spec_from_file_location("project_classification_scoring", entry)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    bundle = run_dir / "standardized_classification"
    bundle.mkdir()
    annotation = {
        "categories": [{"id": i, "name": config.id2label[i]} for i in range(config.num_labels)],
        "samples": [{"sample_id": name, "label": target} for name, target in dataset.samples],
    }
    predictions = []
    with (run_dir / "predictions.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            predictions.append({
                "sample_id": row["image"], "prediction": row["top5"][0]["id"],
                "topk": [item["id"] for item in row["top5"]],
                "scores": [item["score"] for item in row["top5"]],
            })
    scorer.write(bundle / "annotations.json", annotation)
    scorer.write(bundle / "predictions.json", predictions)
    scorer.write(bundle / "protocol.json", {
        "schema": scorer.SCHEMA, "evaluation": scorer.POLICY, "scoring_ready": True,
        "model": "Jayanth2002/dinov2-base-finetuned-SkinDisease",
        "dataset": {"id": "ISIC2018 Task3", "split": "official test; five named categories; AKIEC/BKL excluded",
                    "sources": dataset.sources, "label_mapping": dataset.mapping, "source_class_names": dataset.target_names, "source_rows": dataset.available_rows, "eligible_rows": dataset.total_rows, "excluded_counts": dataset.excluded_counts},
        "artifact_sha256": {name: scorer.file_hash(bundle / name)
                            for name in ("annotations.json", "predictions.json")},
        "completed_sample_ids": [row["sample_id"] for row in predictions],
        "prediction_count": len(predictions), "native_execution": [native_execution],
        "qualification": "Five-category local test subset; all 31 prediction classes retained.",
        "limitations": ["Only MEL/NV/BCC/DF/VASC are evaluated; AKIEC and BKL combine multiple diagnoses and are excluded; no clinical utility claim.",
                        "Overlap with model training images has not been audited."],
    })
    scorer.load_bundle(bundle)
    scorer.write(run_dir / "inference_output.json", {
        "state": "completed", "task": "classification",
        "bundles": ["standardized_classification"],
    })
    subprocess.run([sys.executable, "-I", "-B", str(entry), "--run-dir", str(run_dir)], check=True)
    return scorer.read(bundle / "metrics.json")
