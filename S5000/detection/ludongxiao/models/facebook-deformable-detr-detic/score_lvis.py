#!/usr/bin/env python3
"""Score a completed Detic run with the official LVIS bbox evaluator."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from lvis import LVIS, LVISEval, LVISResults


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    bundle = args.run_dir / "standardized_detection"
    ground_truth = LVIS(str(bundle / "annotations.json"))
    detections = LVISResults(ground_truth, str(bundle / "predictions.json"), max_dets=300)

    # LVIS 0.5.3 uses the NumPy alias that was removed in NumPy 1.24.
    np.float = float
    evaluation = LVISEval(ground_truth, detections, iou_type="bbox")
    evaluation.run()
    evaluation.print_results()

    result = {
        "dataset": "LVIS v1 val", "metric_unit": "fraction", "evaluator": f"lvis {version('lvis')}",
        "max_detections": evaluation.params.max_dets, "images": len(ground_truth.imgs),
        "categories": len(ground_truth.cats),
        "metrics": {key: float(value) if value >= 0 else None for key, value in evaluation.get_results().items()},
    }
    (args.run_dir / "lvis_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
