#!/usr/bin/env python3
"""Run the PekingU RT-DETRv2 R101vd checkpoint on the shared COCO 2017 validation set."""

from pathlib import Path
import sys

MODEL = "PekingU/rtdetr_v2_r101vd"
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "inference"))

from runner import run


def load_adapter(*args):
    from adapter import load
    return load(*args)


if __name__ == "__main__":
    run(ROOT, MODEL, load_adapter)
