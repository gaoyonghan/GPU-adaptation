#!/usr/bin/env python3
"""Run signature detection on Ascend 910B and publish standardized outputs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

MODEL = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL / "inference"))
sys.path.insert(0, str(MODEL / "inference/native"))
from model_paths import expand, values
from run_model import atomic_json

CONFIG = json.loads((MODEL / "inference/entrypoint.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--phase", choices=("smoke", "full"))
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--show-command", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    phase = args.phase or ("smoke" if args.max_images else "full")
    limit = args.max_images if args.max_images is not None else (10 if phase == "smoke" else 0)
    if not (0 < limit < CONFIG["test_images"] if phase == "smoke" else limit == 0):
        parser.error("Smoke requires 1–418 images, and full requires 0.")

    default = "result/run_smoke" if phase == "smoke" else "result/run_910b_001"
    root = (MODEL / (args.output_root or Path(os.environ.get("MODEL_OUTPUT_ROOT", default)))).resolve()
    mapping = values()
    mapping["__OUTPUT_ROOT__"] = str(root)
    record, = CONFIG["commands"]
    command = [expand(value, mapping) for value in record["arguments"]] + ["--max-images", str(limit)]
    env = dict(os.environ, MODEL_OUTPUT_ROOT=str(root))
    env.update(record["environment"])
    if args.show_command:
        print(json.dumps({"commands": [command], "output_root": str(root), "phase": phase}, indent=2))
        return

    status_file = root / "inference_output.json"
    if args.prepare_only:
        old = json.loads(status_file.read_text())
        native = json.loads((root / "m016/m16-yolov8s-signature-detector/status.json").read_text())
        expected = "partial_complete" if phase == "smoke" else "complete"
        if (old.get("phase") != phase or old.get("state") != "failed" or native.get("state") != expected
                or native.get("device") != "npu:0" or native.get("max_images") != limit):
            parser.error("Conversion requires a failed export with matching completed NPU inference.")
    else:
        if any((parent / "inference_output.json").is_file() for parent in root.parents):
            parser.error("Choose a run directory outside existing runs.")
        root.mkdir(parents=True, exist_ok=False)
    status = {"state": "running", "task": CONFIG["task"], "sequence": CONFIG["sequence"],
              "phase": phase, "bundles": []}
    atomic_json(status_file, status)
    try:
        if not args.prepare_only:
            subprocess.run(command, cwd=MODEL, env=env, check=True)
        subprocess.run([sys.executable, str(MODEL / "inference/prepare.py"),
                        "--run-dir", str(root), "--phase", phase], cwd=MODEL, env=env, check=True)
    except BaseException as exc:
        atomic_json(status_file, dict(status, state="failed", reason=str(exc)))
        raise
    print(f"Standardized inference output: {status_file}")


if __name__ == "__main__":
    main()
