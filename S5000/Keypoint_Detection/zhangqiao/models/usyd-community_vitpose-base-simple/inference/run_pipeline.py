"""Run ViTPose inference and publish the standard result manifest."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from output_format import complete_manifest

TASK = Path(__file__).resolve().parents[4]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir", "dataset", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    env = dict(os.environ)

    if not args.prepare_only:
        command = [
            sys.executable,
            "-B",
            str(Path(__file__).with_name("predict.py")),
            "--model-dir",
            str(args.model_dir),
            "--dataset",
            str(args.dataset),
            "--output",
            str(args.output),
            "--device",
            args.device,
            "--batch-size",
            str(args.batch_size),
            "--max-images",
            str(args.limit),
        ]
        subprocess.run(command, check=True, env=env)

    complete_manifest(args.output, inference_executed=not args.prepare_only)
    if args.evaluate:
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(TASK / "evaluate.py"),
                "--run-dir",
                str(args.output.resolve()),
                "--dataset",
                str(args.dataset),
            ],
            check=True,
            env=env,
        )


if __name__ == "__main__":
    main()
