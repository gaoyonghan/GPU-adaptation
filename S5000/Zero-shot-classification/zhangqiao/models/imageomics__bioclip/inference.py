"""Run this archived A100 protocol on S5000."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
MODEL = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL.parents[1]))

from shared.s5000_batch04_special import main

if __name__ == "__main__":
    raise SystemExit(main(MODEL))
