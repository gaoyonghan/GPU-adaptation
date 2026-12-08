"""Resolve model and shared dataset paths."""
import json
import os
from pathlib import Path
import sys

MODEL = Path(__file__).resolve().parents[1]


def values():
    config = json.loads((MODEL / "paths.json").read_text())
    dataset = Path(os.environ.get("MODEL_DATASET_ROOT", config["dataset_root"])).expanduser()
    return {
        "__MODEL_ROOT__": str(MODEL),
        "__DATASET_ROOT__": str((MODEL / dataset).resolve()),
        "__PYTHON__": sys.executable,
    }


def expand(value, mapping):
    for old, new in mapping.items():
        value = value.replace(old, new)
    return value
