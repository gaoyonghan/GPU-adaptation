#!/usr/bin/env python3
"""Run Microsoft Conditional DETR ResNet-50 on the COCO 2017 validation set."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "inference"))

from runner import run


def load_adapter(*args):
    from adapter import load

    return load(*args)


if __name__ == "__main__":
    run(ROOT, "microsoft/conditional-detr-resnet-50", load_adapter)
