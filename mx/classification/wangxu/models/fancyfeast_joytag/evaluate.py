"""Use the benchmark scorer for this model."""
import sys
import subprocess
from pathlib import Path
if __name__ == "__main__":
    raise SystemExit(subprocess.call([sys.executable, str(Path(__file__).parent / 'inference' / 'evaluate_multilabel.py'), *sys.argv[1:]]))
