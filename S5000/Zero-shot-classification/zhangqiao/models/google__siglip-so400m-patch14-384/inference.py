"""Run this archived A100 evaluation protocol on S5000."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
MODEL = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL / "inference"))

from zero_shot_runtime.s5000_siglip_batch03 import main

if __name__ == "__main__":
    raise SystemExit(main(MODEL))
