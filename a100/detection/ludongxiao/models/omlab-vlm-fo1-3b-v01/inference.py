#!/usr/bin/env python3
"""Run the VLM-FO1 COCO validation pipeline."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "inference"))

from pipeline import main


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
    os.environ.setdefault("COCO2017_ROOT", str(dataset_root / "coco2017"))
    if "--warmup" not in options:
        sys.argv.extend(("--warmup", "2"))
    main(ROOT)
