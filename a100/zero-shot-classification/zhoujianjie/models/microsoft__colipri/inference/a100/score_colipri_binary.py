"""Score per-finding binary accuracy from the completed A100 CT-RATE run."""
from pathlib import Path
TASK_ROOT = Path(__file__).resolve().parents[5]
from shared.dataset_paths import raw_dataset, SHARED_DATASET_ROOT

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path("/data/zhoujianjie")
PROJECT = ROOT / "model_inference_for_GPU_adaptation"
SOURCE = TASK_ROOT / 'zhoujianjie/models/microsoft__colipri/result/native_ctrate_restored'
LABELS = raw_dataset('ctrate/multi_abnormality_labels/valid_predicted_labels.csv')
MANIFEST = Path(__file__).resolve().parents[1] / "source/colipri_ctrate_official_preflight.json"


def scoped(path):
    if not ((path.resolve().is_relative_to(ROOT) or path.resolve().is_relative_to(TASK_ROOT)) or path.resolve().is_relative_to(SHARED_DATASET_ROOT)):
        raise ValueError(f"Path outside the A100 project: {path}")
    return path


def read_json(path):
    return json.loads(scoped(path).read_text())


def main(out):
    manifest = read_json(MANIFEST)
    mapping = manifest["official_mapping"]
    source_summary = read_json(SOURCE / "summary.json")
    names = mapping["protocol"]["labels"]
    records = manifest["provisional_manifest"]
    if source_summary["status"] != "completed" or (len(records), len(names)) != (1551, 16):
        raise ValueError("Expected the completed 1,551-volume, 16-finding evaluation")
    with scoped(LABELS).open(newline="") as stream:
        targets = {
            row["VolumeName"]: [int(row[name]) for name in names]
            for row in csv.DictReader(stream)
        }
    confusion = [[0, 0, 0, 0] for _ in names]
    tied = 0
    seen = set()
    for index, record in enumerate(records):
        pred = read_json(SOURCE / "predictions" / f"{index:04d}.json")
        volume = record["provisional_lowest_reconstruction_id"]
        if volume in seen or (pred["index"], pred["volume_name"]) != (index, volume):
            raise ValueError(f"Unexpected prediction identity at index {index}")
        seen.add(volume)
        if targets[volume] != pred["targets"] or len(pred["positive_probabilities"]) != len(names):
            raise ValueError(f"Unexpected labels or scores for {volume}")
        for column, (target, probability) in enumerate(zip(pred["targets"], pred["positive_probabilities"])):
            if target not in (0, 1) or not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError(f"Invalid binary target or score for {volume}, {names[column]}")
            predicted = int(probability >= 0.5)
            confusion[column][2 * target + predicted] += 1
            tied += probability == 0.5
    rows = []
    for name, (tn, fp, fn, tp) in zip(names, confusion):
        rows.append({
            "finding": name, "volumes": len(seen), "positives": tp + fn,
            "negatives": tn + fp, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "accuracy_percent": 100 * (tn + tp) / len(seen),
            "balanced_accuracy_percent": 50 * (tn / (tn + fp) + tp / (tp + fn)),
        })
    result = {
        "status": "completed", "model_id": "microsoft/colipri", "dataset": mapping["dataset"],
        "checkpoint": mapping["checkpoint"], "metric": "per-finding binary accuracy",
        "threshold": 0.5, "positive_rule": "P(present) >= 0.5", "exact_ties": tied,
        "n_volumes": len(seen), "n_findings": len(names),
        "n_binary_decisions": len(seen) * len(names),
        "macro_binary_accuracy_percent": sum(row["accuracy_percent"] for row in rows) / len(rows),
        "macro_balanced_accuracy_percent": sum(row["balanced_accuracy_percent"] for row in rows) / len(rows),
        "official_binary_accuracy_reference": None, "evaluation_kind": "engineering_baseline",
        "source_summary": str(SOURCE / "summary.json"),
        "per_finding": rows,
    }
    out = scoped(out)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "per_finding.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
