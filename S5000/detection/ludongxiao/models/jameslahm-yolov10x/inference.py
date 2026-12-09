"""Start the model's S5000 environment and its checked-in inference workflow."""
import argparse
from pathlib import Path
import subprocess


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0, help="Physical S5000 card number")
    parser.add_argument("--mode", choices=("smoke", "full"), default="full")
    args = parser.parse_args()
    model = Path(__file__).resolve().parent
    launcher = model.parents[2] / "run-s5000.sh"
    subprocess.run(["bash", str(launcher), str(model), str(args.gpu), args.mode], check=True)
