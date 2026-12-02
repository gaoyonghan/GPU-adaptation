"""Run this model's A100 evaluation."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR.parents[1]))
from shared.native_entry_runtime import inference_main

if __name__ == "__main__":
    raise SystemExit(inference_main(MODEL_DIR))
