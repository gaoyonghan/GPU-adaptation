#!/usr/bin/env python3
from pathlib import Path
import sys

MODEL = "unity/inference-engine-blaze-face"
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "inference"))

from runner import run


def load_adapter(*args):
    from adapter import load
    return load(*args)


if __name__ == "__main__":
    run(
        ROOT, MODEL, load_adapter,
        default_annotations=ROOT.parents[3] / "dataset/coco2017_faces.json",
    )
