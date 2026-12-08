"""Run this model from its own directory or from the project root."""
import argparse
import json
import os
import sys
import platform
import re
import importlib.metadata
from collections import Counter
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

MODEL = Path(__file__).resolve().parent
PERSON = MODEL.parent.parent
PROJECT = PERSON.parent.parent


def main():
    config = json.loads((MODEL / "inference/entrypoint.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=config["model_id"])
    parser.add_argument("--phase", choices=config["phases"], default="full")
    parser.add_argument("--data", type=Path, default=PROJECT / "dataset" / config["dataset"])
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--smoke-root", type=Path)
    parser.add_argument("--device", default="npu:0")
    if config["model_id"].startswith("lxyuan/"):
        parser.add_argument("--split", choices=["test", "validation"], default="test")
    args = parser.parse_args()
    if not re.fullmatch(r'npu:(0|[1-9][0-9]*)', args.device):
        parser.error('--device must name exactly one NPU (npu:x)')
    if args.phase != 'preflight' and args.output_root is None:
        parser.error('--output-root is required')
    weights = MODEL / "weights"
    data = args.data.resolve()
    print(f"{config['model_id']} | {args.phase}\nweights: {weights}\ndata: {data}", flush=True)
    if args.phase == "preflight":
        return
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[key] = "1"
    contract = run_path(str(MODEL / "inference/output_format/classification.py"))
    run = args.output_root.resolve()
    if args.phase == 'full':
        smoke_root = (args.smoke_root or run.parent / 'run_smoke').resolve()
        if run.is_relative_to(smoke_root) or smoke_root.is_relative_to(run):
            parser.error("smoke and full results must be in independent directories")
        smoke = json.loads((smoke_root / 'inference_output.json').read_text())
        if smoke.get('state') != 'completed' or smoke.get('model_id') != config['model_id'] or smoke.get('phase') != 'smoke':
            parser.error('--smoke-root must contain a completed smoke run for this model')
    run.mkdir(parents=True, exist_ok=True)
    if (run / 'inference_output.json').exists():
        parser.error("--output-root already contains a run")
    write = contract["write"]
    state = dict(task="classification", model_id=config["model_id"], phase=args.phase, status="running", bundles=[])
    def record():
        state["state"] = state["status"]
        write(run / "inference_output.json", state)
        write(run / "status.json", {k: state[k] for k in ("model_id", "phase", "status")})
    record()
    print(f"run-dir: {run}", flush=True)
    try:
        for path in [data, *(weights / name for name in config["required_weights"])]:
            if not path.exists():
                raise FileNotFoundError(path)
        if not any(p.suffix in {".bin", ".safetensors", ".pt", ".h5"} for p in weights.iterdir()):
            raise FileNotFoundError(f"Missing model weights: {weights}")
        ctx = SimpleNamespace(model_id=config["model_id"], phase=args.phase, weights=weights, data=data,
                              run=run, contract=contract, device=args.device, split=getattr(args, "split", None))
        run_path(str(MODEL / config["native"]))["run"](ctx)
        annotation, predictions, _ = contract["load_bundle"](run / "score_classification")
        versions = {}
        for package in ("torch", "torch-npu", "torchvision", "transformers", "timm", "numpy", "Pillow", "scikit-learn", "safetensors"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = None
        names = {row["id"]: row["name"] for row in annotation["categories"]}
        write(run / "reproducibility.json", {
            "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "packages": versions, "phase": args.phase, "data": str(data), "weights": str(weights),
            "samples": len(predictions),
            "class_counts": dict(Counter(names[row["label"]] for row in annotation["samples"])),
            "native_sha256": contract["file_hash"](MODEL / config["native"]),
            "expected_reference_samples": config.get("reference_samples"),
        })
        expected = config.get("reference_samples")
        if getattr(args, "split", None) == "validation":
            expected = 1165
        if args.phase == "full" and expected is not None and len(predictions) != expected:
            raise ValueError(f"Full sample count {len(predictions)} != notebook reference {expected}. Check --data and split.")
        if args.phase == "smoke" and not 1 <= len(predictions) <= 10:
            raise ValueError("Invalid smoke sample count")
        if args.phase == "full":
            hashes = {p.relative_to(weights).as_posix(): contract["file_hash"](p)
                      for p in sorted(weights.rglob("*")) if p.is_file() and p.name != "weight_verification.json" and not any(part in {".cache", ".git", "__pycache__", "runs"} or part.startswith("checkpoint-") for part in p.relative_to(weights).parts) and p.name != "training_args.bin"}
            verification = dict(model_id=config["model_id"], source_repository="https://huggingface.co/" + config["model_id"],
                                model_load_tested=True, run=run.name, sha256=hashes)
            write(run / "weight_verification.json", verification)
        state.update(status="completed", bundles=["score_classification"], samples=len(predictions))
    except BaseException as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        record()
if __name__ == "__main__":
    main()
