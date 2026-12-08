#!/usr/bin/env python3
"""Unified inference entry: native run -> standardized scoring bundle."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

MODEL = Path(__file__).resolve().parent
CONFIG = json.loads((MODEL / "inference/entrypoint.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["smoke", "full"], default="full")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="npu:0", help="One Ascend device npu:N")
    args = parser.parse_args()

    if args.phase == "smoke" and not args.limit:
        args.limit = 10
    if args.limit < 0:
        parser.error("limit must be nonnegative")
    if args.output_root is None:
        prefix = "smoke" if args.phase == "smoke" else "run"
        for i in range(1, 1000000):
            root = MODEL / "result" / f"{prefix}_{i:03d}"
            try:
                root.mkdir(parents=True)
                break
            except FileExistsError:
                continue
        else:
            raise RuntimeError("No available output directory")
    else:
        root = MODEL / args.output_root
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(root)
    if not root.is_absolute():
        root = MODEL / root
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1",
               ASCEND_CACHE_PATH=str(root), ASCEND_PROCESS_LOG_PATH=str(root))
    cmd = [sys.executable, str(MODEL / "inference/native/run_model.py"),
           "--config", str(MODEL / "inference/entrypoint.json"),
           "--output", str(root), "--batch-size", str(CONFIG["batch_size"]), "--device", args.device]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    subprocess.run(cmd, check=True, env=env)
    subprocess.run([sys.executable, str(MODEL / "inference/prepare.py"), "--run-dir", str(root), "--phase", args.phase],
                   check=True, env=env)
    print(json.dumps({"state": "completed", "run": str(root)}))


if __name__ == "__main__":
    main()
