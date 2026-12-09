import argparse
import json
import subprocess
import sys
from pathlib import Path

from src.config import load_json
from src.evaluation.registry import EVALUATORS


def main():
    parser = argparse.ArgumentParser(description="Evaluate normalized task predictions on a benchmark")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, help="Override predictions from the config")
    parser.add_argument("--ground-truth", type=Path, help="Override ground_truth from the config")
    parser.add_argument("--output", type=Path, help="Override metrics output from the config")
    parser.add_argument("--run-dir", type=Path, help="Run with an existing classification scoring bundle")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_json(config_path)
    if config.get("format") == "existing_classification_bundle":
        if args.run_dir is None:
            parser.error("--run-dir is required for an existing scoring bundle")
        evaluator = Path(__file__).resolve().parent.parent / "evaluate.py"
        subprocess.run(
            [sys.executable, "-B", str(evaluator), "--run-dir", str(args.run_dir.resolve())],
            check=True,
        )
        return
    project_dir = Path(__file__).resolve().parent
    if args.predictions:
        config["predictions"] = str(args.predictions)
    if args.ground_truth:
        config["ground_truth"] = str(args.ground_truth)
    for key in ("predictions", "ground_truth"):
        path = Path(config[key])
        config[key] = str(path if path.is_absolute() else project_dir / path)
    output_path = args.output or Path(config["output"])
    config["output"] = str(
        output_path if output_path.is_absolute() else project_dir / output_path
    )
    evaluate = EVALUATORS[config.get("task", "classification")]
    metrics = evaluate(config)
    output = Path(config["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
