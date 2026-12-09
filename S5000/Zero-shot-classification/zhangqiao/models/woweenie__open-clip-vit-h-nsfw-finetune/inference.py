"""Run the A100 Cashbox protocol on S5000."""
from pathlib import Path
import sys
MODEL = Path(__file__).resolve().parent
sys.path[:0] = [str(MODEL.parents[1]), str(MODEL / "inference")]
from s5000_cashbox import main
if __name__ == "__main__":
    raise SystemExit(main(MODEL))
