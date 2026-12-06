#!/usr/bin/env python3
"""Delegate to inference/output_format/prepare_classification.py."""
import runpy
import sys
from pathlib import Path

MODEL = Path(__file__).resolve().parents[1]
target = MODEL / "inference/output_format/prepare_classification.py"
sys.argv = [str(target)] + sys.argv[1:]
runpy.run_path(str(target), run_name="__main__")
