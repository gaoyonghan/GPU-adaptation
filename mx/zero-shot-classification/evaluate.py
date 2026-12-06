#!/usr/bin/env python3
"""Score a completed model run under this task using the shared Top-1 contract."""
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
TASK_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = TASK_ROOT.parent
sys.path.insert(0, str(TASK_ROOT / "zhoujianjie"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    candidates = [args.run_dir]
    if not args.run_dir.is_absolute():
        candidates.extend([PROJECT_ROOT / args.run_dir, TASK_ROOT / args.run_dir])
    run = next((path.resolve() for path in candidates if path.is_dir()), candidates[0].resolve())
    model = run.parent.parent
    if (run.parent.name != "result" or model.parent != TASK_ROOT / "zhoujianjie/models"
            or not (model / "model_config.json").is_file()):
        parser.error("run-dir must identify a run inside this task's model result directory")
    from shared.handoff_runtime import evaluate_run
    print(json.dumps(evaluate_run(model, run), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
