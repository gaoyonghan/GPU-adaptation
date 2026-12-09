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
        "model": "dima806/facial_age_image_detection",
        "dataset": {"id": "UTKFace", "split": "local train snapshot; all 23704 rows",
                    "sources": dataset.sources, "label_mapping": dataset.mapping},
        "artifact_sha256": {name: scorer.file_hash(bundle / name)
                            for name in ("annotations.json", "predictions.json")},
        "completed_sample_ids": [row["sample_id"] for row in predictions],
        "prediction_count": len(predictions), "native_execution": [native_execution],
        "qualification": "Exact source ages mapped to all 23 native model bins; 90 maps to 81-90 and 91+ to 90+, matching author notebook.",
        "limitations": ["Local data is marked train; independence from model training and evaluation data is unverified.",
                        "Overlap with model training images has not been audited."],
    })
    scorer.load_bundle(bundle)
    scorer.write(run_dir / "inference_output.json", {
        "state": "completed", "task": "classification",
        "bundles": ["standardized_classification"],
    })
    subprocess.run([sys.executable, "-I", "-B", str(entry), "--run-dir", str(run_dir)], check=True)
    return scorer.read(bundle / "metrics.json")
