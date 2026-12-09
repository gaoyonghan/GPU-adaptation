#!/usr/bin/env python3
"""Run the ArmVectores handwritten word detector on a COCO-format dataset."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "inference"))

from runner import run


def load_adapter(*args):
    from adapter import load

    return load(*args)


if __name__ == "__main__":
    run(ROOT, "armvectores/yolov8n_handwritten_text_detection", load_adapter)
