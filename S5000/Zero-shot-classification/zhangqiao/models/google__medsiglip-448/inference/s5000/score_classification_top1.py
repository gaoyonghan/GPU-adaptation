"""Recompute PCam two-class Top-1 from the saved MedSigLIP score differences."""

import argparse
import json
from pathlib import Path

import numpy as np


MODEL_DIR = Path(__file__).resolve().parents[2]


def score(prediction_file):
    with np.load(prediction_file, allow_pickle=False) as data:
        targets = data["targets"]
        scores = data["scores"]
    if targets.ndim != 1 or scores.shape != targets.shape or not targets.size:
        raise ValueError("Expected equal nonempty one-dimensional target and score arrays")
    if not np.isfinite(scores).all() or not np.isin(targets, [0, 1]).all():
        raise ValueError("Scores must be finite and targets must be binary")
    predicted = (scores > 0).astype(np.int64)
    correct = int(np.count_nonzero(predicted == targets))
    return {
        "model_id": "google/medsiglip-448",
        "dataset": "PatchCamelyon test",
        "metric": "top1_accuracy",
        "metric_unit": "fraction",
        "top1_accuracy": correct / targets.size,
        "correct": correct,
        "num_samples": int(targets.size),
        "ties": int(np.count_nonzero(scores == 0)),
        "score_definition": "scores = class_1_score - class_0_score; choose class 1 iff scores > 0; ties choose class 0",
        "prediction_file": prediction_file.name,
        "evaluation_kind": "engineering_baseline",
        "strict_official_acceptance": False,
        "gpu_used_for_scoring": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=MODEL_DIR / "result/native_20261124T043155/predictions.npz")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = score(args.predictions)
    output = args.output or args.predictions.with_name("classification_top1.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
