#!/usr/bin/env python3
"""Unified entry: native inference -> standardized bundle -> inference_output.json."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

MODEL = Path(__file__).resolve().parent
CONFIG = json.loads((MODEL / "inference/entrypoint.json").read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["smoke", "full", "preflight"], default="full")
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.output_root is None:
        prefix = "smoke" if args.phase == "smoke" else "run"
        for i in range(1, 1000000):
            candidate = MODEL / "result" / f"{prefix}_{i:03d}"
            try:
                candidate.mkdir(parents=True)
            except FileExistsError:
                continue
            break
        else:
            raise RuntimeError("No available output directory")
        root = candidate
    else:
        root = Path(args.output_root)
    if not root.is_absolute():
        root = MODEL / root
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "inference_output.json"
    if manifest.exists():
        raise FileExistsError(f"Existing inference output: {manifest}")
    write(manifest, dict(task="classification", phase=args.phase, state="running", bundles=[]))

    if args.phase == "preflight":
        print(json.dumps({"model": str(MODEL), "run": str(root),
                          "dataset": CONFIG["dataset_root"], "weights": CONFIG["weights"]},
                         ensure_ascii=False, indent=2))
        write(manifest, dict(task="classification", phase="preflight", state="preflight", bundles=[]))
        return

    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    cmd = [sys.executable, str(MODEL / "inference/native/run_model.py"),
           "--config", str(MODEL / "inference/entrypoint.json"),
           "--output", str(root), "--batch-size", str(CONFIG["batch_size"])]
    if args.phase == "smoke" and not args.limit:
        args.limit = 10
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    subprocess.run(cmd, check=True, env=env)
    subprocess.run([sys.executable, str(MODEL / "inference/prepare.py"), "--run-dir", str(root),
                    "--categories", str(MODEL / "inference/output_format/categories.json")],
                   check=True, env=env)
    print(json.dumps({"state": "completed", "run": str(root)}))


if __name__ == "__main__":
    main()
