"""Score the saved Camie logits using the model's Danbooru benchmark."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'inference'))
from camie_benchmark import score_run
if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', required=True,type=Path)
    score_run(p.parse_args().run_dir)
