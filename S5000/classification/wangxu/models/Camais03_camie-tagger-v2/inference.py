#!/usr/bin/env python3
from pathlib import Path
import sys

MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR / "inference"))
from benchmark_spec import WEIGHTS
from camie_benchmark import main

if __name__ == "__main__":
    main(MODEL_DIR, WEIGHTS['Camais03/camie-tagger-v2'])
