#!/usr/bin/env python3
"""Run the published YOLOv8n table detector on the shared validation datasets."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "inference"))

from runner import run


def load_adapter(*args):
    from adapter import load

    return load(*args)


if __name__ == "__main__":
    run(ROOT, "keremberke/yolov8n-table-extraction", load_adapter)
