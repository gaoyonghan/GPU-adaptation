#!/usr/bin/env python3
"""Full-dataset inference and Top-1 scoring for this model."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR.parents[1]))
sys.path.insert(0, str(MODEL_DIR))
from inference.runtime import inference_main

if __name__ == "__main__":
    raise SystemExit(inference_main(MODEL_DIR))
