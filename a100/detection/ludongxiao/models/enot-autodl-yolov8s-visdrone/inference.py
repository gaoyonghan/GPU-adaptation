#!/usr/bin/env python3
"""Run the publisher's ENOT x2 YOLOv8s VisDrone checkpoint on full COCO val2017."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "inference"))

from runner import run


def load_adapter(*args):
    from adapter import load

    return load(*args)


if __name__ == "__main__":
    run(ROOT, "ENOT-AutoDL/yolov8s_visdrone", load_adapter)
