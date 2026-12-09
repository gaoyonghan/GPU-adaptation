"""Run ObjectNet MVT on S5000."""
import sys
from pathlib import Path
MODEL = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL.parents[1]))
from shared.s5000_objectnet_mvt import main
if __name__ == "__main__":
    raise SystemExit(main(MODEL))
