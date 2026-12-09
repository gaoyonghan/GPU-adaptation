"""Run this model's archived A100 protocol on S5000."""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
MODEL = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL / "inference"))

from zero_shot_runtime.s5000_zero_shot_batch02 import main

if __name__ == "__main__":
    raise SystemExit(main(MODEL))
