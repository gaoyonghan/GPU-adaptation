#!/usr/bin/env python3
"""Run the extended person segmentation checkpoint for COCO bounding-box evaluation."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "inference"))

from runner import run


def load_adapter(*args):
    from adapter import load

    return load(*args)


if __name__ == "__main__":
    run(
        ROOT, "RyanJames/yolo12l-person-seg", load_adapter,
        default_annotations=ROOT.parents[3] / "dataset/coco2017_person.json",
    )
