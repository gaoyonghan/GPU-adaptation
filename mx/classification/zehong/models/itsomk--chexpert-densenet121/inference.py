"""CheXpert inference; calculate metrics separately with the documented scorer."""

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
DEFAULT_DEVICE = "cuda"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=HERE / "weights")
    parser.add_argument(
        "--dataset-root", type=Path, default=PROJECT / "dataset" / "chexpert"
    )
    parser.add_argument(
        "--output-root", "--output-dir", type=Path, default=HERE / "result" / "run_001"
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", "--workers", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--device", choices=["cuda", "npu"], default=DEFAULT_DEVICE)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0 or args.warmup_steps < 0:
        parser.error(
            "batch size must be positive; workers and warmup steps must be nonnegative"
        )
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")
    for name in ("weights", "dataset_root", "output_root"):
        path = getattr(args, name).expanduser()
        setattr(
            args,
            name,
            (HERE / path).resolve() if not path.is_absolute() else path.resolve(),
        )
    if args.output_root.exists():
        parser.error(
            "Output exists; choose a new --output-root to preserve previous results"
        )
    from inference.model import LABELS, MODEL_ID, SCHEMA, UNCERTAIN_TO_ZERO, load_model
    from inference.runtime import run

    run(args, MODEL_ID, LABELS, SCHEMA, load_model, UNCERTAIN_TO_ZERO)


if __name__ == "__main__":
    main()
