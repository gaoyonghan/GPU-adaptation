#!/usr/bin/env python3
"""Run the roof detector on the shared COCO 2017 or roof validation images."""

from pathlib import Path
import sys

MODEL = "Yifeng-Liu/rt-detr-finetuned-for-satellite-image-roofs-detection"
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "inference"))

from runner import run


def load_adapter(*args):
    from adapter import load
    return load(*args)


if __name__ == "__main__":
    run(ROOT, MODEL, load_adapter)
