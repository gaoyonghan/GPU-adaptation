#!/usr/bin/env python3
"""Run the published YOLOv8n table detector on the shared validation datasets."""

import json
import os
from unittest.mock import patch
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
        sys.argv.extend(("--dataset", str(dataset_root / "keremberke-table-extraction-val")))
    if not options.intersection({"-h", "--help"}):
        # Legacy Ultralytics resolves its configuration via Path.home() on import.
        home = ROOT / "result/.cache/runtime_home"
        config = home / ".config/Ultralytics/settings.yaml"
        config.parent.mkdir(parents=True, exist_ok=True)
        settings = {"datasets_dir": str(dataset_root), "weights_dir": str(ROOT / "weights"),
                    "runs_dir": str(ROOT / "result"), "sync": False, "uuid": 0,
                    "settings_version": "0.0.1"}
        config.write_text(json.dumps(settings), encoding="utf-8")
        with patch.object(Path, "home", return_value=home):
            import ultralytics
        if ultralytics.__version__ != "8.0.21":
            raise RuntimeError("Activate the Ultralytics 8.0.21 A100 environment.")
    run(ROOT, "keremberke/yolov8n-table-extraction", load_adapter)
