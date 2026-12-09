#!/usr/bin/env python3
"""Infer the traffic accident detector on the validation set."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "inference"))

from runner import run

MODEL = "Enos-123/traffic-accident-detection-yolo11x"
VALIDATION = ROOT.parents[3] / "dataset/roboflow-traffic-accident-detection-v1-val"


def load_adapter(*args):
    from adapter import load
    return load(*args)


if __name__ == "__main__":
    run(ROOT, MODEL, load_adapter, default_dataset=VALIDATION)
