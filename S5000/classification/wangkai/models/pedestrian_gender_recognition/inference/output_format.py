import importlib.util
import json
from pathlib import Path
import subprocess
import sys


def score_run(run_dir, dataset, config, project_dir, native_execution):
    """Preserve native ranking, combine independent ground truth and call the shared scorer."""
    entry = Path(project_dir) / "classification/evaluate.py"
    spec = importlib.util.spec_from_file_location("project_classification_scoring", entry)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    bundle = run_dir / "standardized_classification"
    bundle.mkdir()
    annotations = {
        "categories": [{"id": idx, "name": config.id2label[idx]} for idx in range(config.num_labels)],
        "samples": [{"sample_id": name, "label": target} for name, target in dataset.samples],
    }
    predictions = []
    with (run_dir / "predictions.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            native = json.loads(line)
            ranked = native["top2"]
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
        "model": "NTQAI/pedestrian_gender_recognition",
        "dataset": {
            "id": "nateraw/fairface",
            "revision": dataset.revision,
            "split": dataset.split,
            "ground_truth_manifest": str(dataset.label_path),
            "manifest_sha256": dataset.manifest_sha256,
        },
        "artifact_sha256": {name: scorer.file_hash(bundle / name)
                            for name in ("annotations.json", "predictions.json")},
        "completed_sample_ids": [row["sample_id"] for row in predictions],
        "prediction_count": len(predictions),
        "native_execution": [native_execution],
        "qualification": "FairFace validation face images; Female=0 and Male=1 mapped by source label; native ranking preserved; not a PETA pedestrian benchmark.",
    })
    scorer.load_bundle(bundle)
    scorer.write(run_dir / "inference_output.json", {
        "state": "completed", "task": "classification", "bundles": ["standardized_classification"],
    })
    subprocess.run([sys.executable, "-I", "-B", str(entry), "--run-dir", str(run_dir)], check=True)
    return scorer.read(bundle / "metrics.json")
