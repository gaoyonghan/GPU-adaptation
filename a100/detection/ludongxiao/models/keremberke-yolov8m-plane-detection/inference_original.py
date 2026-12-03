#!/usr/bin/env python3
"""Evaluate the original model on Overhead Plane Detector v4 validation."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parents[3] / "dataset/overhead-plane-detector-v4-valid"
sys.path.insert(0, str(ROOT / "inference"))
from runner import run


def load_planes(*args):
    from adapter import load
    return load(*args, original_dataset=True)


if __name__ == "__main__":
    run(ROOT, "keremberke/yolov8m-plane-detection", load_planes,
        default_dataset=DATASET, category_scope="Overhead Plane Detector v4 valid, planes category 0")
