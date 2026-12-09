#!/usr/bin/env python3
"""Run the VLM-FO1 COCO validation pipeline."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "inference"))

from pipeline import main


if __name__ == "__main__":
    main(ROOT)
