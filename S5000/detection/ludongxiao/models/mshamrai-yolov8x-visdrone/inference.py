#!/usr/bin/env python3
"""Run the published YOLOv8x model and save VisDrone-format detection categories."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "inference"))

from runner import run


def load_adapter(*args):
    from adapter import load
    return load(*args)


if __name__ == "__main__":
    run(ROOT, "mshamrai/yolov8x-visdrone", load_adapter)
