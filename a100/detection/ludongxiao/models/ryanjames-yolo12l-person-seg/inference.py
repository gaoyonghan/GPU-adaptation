#!/usr/bin/env python3
"""Run the extended person segmentation checkpoint for COCO bounding-box evaluation."""

import os
from pathlib import Path
import sys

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
        sys.argv.extend(("--dataset", str(os.environ.get("COCO2017_ROOT", dataset_root / "coco2017"))))
    if "--annotations" not in options:
        annotation = os.environ.get("A100_PERSON_ANNOTATIONS", dataset_root / "coco2017_person.json")
        sys.argv.extend(("--annotations", str(annotation)))
    run(
        ROOT, "RyanJames/yolo12l-person-seg", load_adapter,
        default_annotations=ROOT.parents[3] / "dataset/coco2017_person.json",
    )
