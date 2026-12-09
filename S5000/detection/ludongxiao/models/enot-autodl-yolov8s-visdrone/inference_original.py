#!/usr/bin/env python3
"""Evaluate the ENOT x2 checkpoint on all ten VisDrone2019-DET val classes."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parents[3] / "dataset/visdrone2019-det-val-enot"
sys.path.insert(0, str(ROOT / "inference"))
from runner import run


def load_visdrone(*args):
    from adapter import load
    return load(*args, visdrone=True)


if __name__ == "__main__":
    run(ROOT, "ENOT-AutoDL/yolov8s_visdrone", load_visdrone, default_dataset=DATASET,
        image_subdir="VisDrone2019-DET-val/images",
        category_scope="VisDrone2019-DET val, all ten source categories")
