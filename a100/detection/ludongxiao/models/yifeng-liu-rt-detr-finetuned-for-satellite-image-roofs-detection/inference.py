#!/usr/bin/env python3
"""Run the roof detector on the shared COCO 2017 or roof validation images."""

import os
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
    os.environ["DETECTION_ENV_READY"] = str(ROOT)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    dataset_root = Path(os.environ.get("A100_DATASET_ROOT", ROOT.parents[3] / "dataset"))
    options = {arg.split("=", 1)[0] for arg in sys.argv[1:]}
    if "--device" not in options:
        sys.argv.extend(("--device", "cuda:0"))
    if "--dataset" not in options:
        sys.argv.extend(("--dataset", str(dataset_root / "satellite-building-segmentation")))
    run(ROOT, MODEL, load_adapter)
