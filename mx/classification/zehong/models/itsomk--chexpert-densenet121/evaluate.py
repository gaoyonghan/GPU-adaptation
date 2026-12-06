"""Use the benchmark scorer for this model."""
import runpy
from pathlib import Path
if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[3]/'evaluate_chexpert_auroc.py'),run_name="__main__")
