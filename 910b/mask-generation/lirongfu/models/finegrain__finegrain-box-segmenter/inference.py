"""Run this model using the shared mask launcher."""

import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR.parents[1]))
from mask_runtime.launcher import (
    main,  # noqa: E402 - contributor package follows script-relative path setup
)

if __name__ == "__main__":
    raise SystemExit(main(MODEL_DIR))
