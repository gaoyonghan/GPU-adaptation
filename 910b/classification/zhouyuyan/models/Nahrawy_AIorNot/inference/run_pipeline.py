"""Native prediction, model-local conversion and original company CLI scoring."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

MODEL = Path(__file__).resolve().parents[1]
TASK = MODEL.parents[2]
sys.path.insert(0, str(TASK))
from output_format import complete_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not args.prepare_only:
        command = [sys.executable, "-B", str(MODEL / "inference/predict.py"),
                   "--dataset", str(args.dataset), "--output", str(args.output),
                   "--device", args.device, "--batch-size", str(args.batch_size),
                   "--workers", str(args.workers), "--warmup", str(args.warmup), "--limit", str(args.limit)]
        subprocess.run(command, check=True)
    complete_manifest(args.output, "prepared_existing" if args.prepare_only else "native_inference",
                      not args.prepare_only)
    if args.evaluate:
        subprocess.run([sys.executable, "-B", str(TASK / "evaluate.py"),
                        "--run-dir", str(args.output.resolve())], check=True)
        metrics = json.loads((args.output / "metrics.json").read_text())["metrics"]
        timing = json.loads((args.output / "forward_timing.json").read_text())
        print("Top-1: {:.4f}%".format(metrics["top1_accuracy"] * 100), flush=True)
        value = metrics["top5_accuracy"]
        print("Top-5: N/A" if value is None else "Top-5: {:.4f}%".format(value * 100), flush=True)
        print("Mean forward: {:.4f} ms/image (batch-amortized)".format(timing["amortized_forward_ms_per_image"]), flush=True)
    print("Standardized output:", args.output / "inference_output.json", flush=True)


if __name__ == "__main__":
    main()
