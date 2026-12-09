"""Run this model with the shared classification CLI."""

import importlib
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR / "inference"))
main = importlib.import_module("classification_runtime.launcher").main
if __name__ == "__main__":
    raise SystemExit(main(MODEL_DIR))
