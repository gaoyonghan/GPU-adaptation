#!/usr/bin/env python3
"""Run YOLOv11n face detection on Ascend 910B and export project predictions."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

MODEL = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL / "inference"))
sys.path.insert(0, str(MODEL / "inference/native"))
from detection_core import atomic_json
from model_paths import expand, values

CONFIG = json.loads((MODEL / "inference/entrypoint.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--phase", choices=("smoke", "full"))
    parser.add_argument("--max-images", type=int, help="Positive values select a smoke test.")
    parser.add_argument("--output-root", type=Path, help="New run directory, relative to the model.")
    parser.add_argument("--show-command", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="Retry conversion for the selected run.")
    args = parser.parse_args()
    limit = args.max_images
    phase = args.phase or ("smoke" if limit else "full")
    if limit is None:
        limit = 10 if phase == "smoke" else 0
    if not (0 < limit < 3226 if phase == "smoke" else limit == 0):
        parser.error("Use 1–3225 images for smoke or 0 for full.")

    default = "result/run_smoke" if phase == "smoke" else "result/run_910b_001"
    root = (MODEL / (args.output_root or Path(os.environ.get("MODEL_OUTPUT_ROOT", default)))).resolve()
    mapping = values()
    mapping["__OUTPUT_ROOT__"] = str(root)
    record, = CONFIG["commands"]
    command = [expand(value, mapping) for value in record["arguments"]]
    command += ["--max-images", str(limit)]
    environment = dict(os.environ, MODEL_OUTPUT_ROOT=str(root))
    environment.update({key: expand(value, mapping) for key, value in record["environment"].items()})
    if args.show_command:
        print(json.dumps({"phase": phase, "commands": [command]}, indent=2))
        return

    status_path = root / "inference_output.json"
    native_path = root / "m026/status.json"
    if args.prepare_only:
        native = json.loads(native_path.read_text())
        status = json.loads(status_path.read_text())
        if (native.get("phase") != phase or native.get("completed_images") != (limit or 3226)
                or status.get("phase") != phase or status.get("state") != "failed"):
            parser.error("Conversion retry requires a failed conversion and matching native run.")
    else:
        root.mkdir(parents=True, exist_ok=False)

    status = {"state": "running", "task": CONFIG["task"], "sequence": CONFIG["sequence"],
              "phase": phase, "bundles": []}
    atomic_json(status_path, status)
    try:
        if not args.prepare_only:
            subprocess.run(command, cwd=MODEL, env=environment, check=True)
        subprocess.run(
            [sys.executable, str(MODEL / "inference/prepare.py"),
             "--run-dir", str(root), "--phase", phase],
            cwd=MODEL, env=environment, check=True,
        )
    except BaseException as exc:
        atomic_json(status_path, dict(status, state="failed", reason=str(exc)))
        raise
    print(f"Standardized inference output: {status_path}")


if __name__ == "__main__":
    main()
