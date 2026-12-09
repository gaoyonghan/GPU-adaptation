#!/usr/bin/env python3
import argparse
from importlib.metadata import version
import json
import os
import subprocess
from pathlib import Path
import sys
import tempfile
import traceback
from time import perf_counter

sys.dont_write_bytecode = True
import torch
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parents[3]
CHECKPOINT_REVISION = "68dc76680a5bf3bdf670669f3025dc9be2e30781"
DTYPES = {"float32": torch.float32}

sys.path.insert(0, str(MODEL_DIR / "inference"))
from imagenet_eval import evaluate
from projected_data import ImageNetValidation
from projection import ProjectedSwinForImageClassification
from output_format import score_run
from run_record import capture_output, resolve_result_dir, timestamp, update_status, write_json


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate microsoft/swin-base-patch4-window7-224-in22k on ImageNet-1K with one MUSA GPU."
    )
    parser.add_argument("--input", type=Path, default=PROJECT_DIR / "dataset/imagenet-1k/val")
    parser.add_argument("--result-dir", type=Path, default=MODEL_DIR / "result")
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--precision", choices=tuple(DTYPES), default="float32")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--warmup-batches", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Evaluate only the first N manifest rows.")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive integers.")
    if args.num_workers < 0 or args.warmup_batches < 0:
        parser.error("--num-workers and --warmup-batches must be nonnegative.")

    try:
        result_root = resolve_result_dir(MODEL_DIR, args.result_dir)
    except ValueError as error:
        parser.error(str(error))
    result_root.mkdir(parents=True, exist_ok=True)
    prefix = "smoke_" if args.limit is not None else "imagenet_val_"
    run_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=result_root))
    write_json(run_dir / "run_record.json", {
        "model": "microsoft/swin-base-patch4-window7-224-in22k",
        "checkpoint_revision": CHECKPOINT_REVISION,
        "started_at": timestamp(),
        "python": sys.executable,
        "argv": [sys.executable, *sys.argv],
        "pid": os.getpid(),
        "options": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "musa_visible_devices": os.environ.get("MUSA_VISIBLE_DEVICES"),
    })
    update_status(run_dir, state="running", phase="initializing",
                  started_at=timestamp(), completed_images=0, pid=os.getpid())
    with capture_output(run_dir):
        print(f"Results: {run_dir}", flush=True)
        try:
            run_inference(args, run_dir)
        except KeyboardInterrupt:
            update_status(run_dir, state="interrupted", finished_at=timestamp(), exit_code=130)
            print("Run interrupted.", file=sys.stderr, flush=True)
            return 130
        except Exception as error:
            traceback.print_exc()
            update_status(run_dir, state="failed", finished_at=timestamp(),
                          exit_code=1, error_type=type(error).__name__, error=str(error))
            return 1
        update_status(run_dir, state="completed", phase="completed",
                      finished_at=timestamp(), exit_code=0)
    return 0


def run_inference(args, run_dir):
    weights = MODEL_DIR / "weights"
    subprocess.run([sys.executable, "-I", "-B", str(MODEL_DIR / "inference/download_weights.py")], check=True)

    import torch_musa  # Registers the MUSA backend.

    device = torch.device(args.device)
    if device.type != "musa" or device.index not in (None, 0):
        raise ValueError("Use --device musa:0 with one selected physical S5000 GPU.")
    if torch.musa.device_count() != 1 or not torch.musa.is_available():
        raise ValueError("Set MUSA_VISIBLE_DEVICES to exactly one physical GPU index.")

    dtype = DTYPES[args.precision]
    processor = AutoImageProcessor.from_pretrained(
        weights, local_files_only=True, use_fast=False
    )
    dataset = ImageNetValidation(args.input, processor, args.limit)
    if args.limit is None and dataset.manifest_count != 50000:
        raise ValueError("Expected the full 50,000-image ImageNet validation manifest.")
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        multiprocessing_context="spawn" if args.num_workers else None,
    )
    device_name = torch.musa.get_device_name(device)
    print(f"Using {device_name} ({device}, {args.precision}); images: {len(dataset):,}.", flush=True)
    update_status(run_dir, phase="loading_model", total_images=len(dataset), device=str(device), precision=args.precision)
    load_start = perf_counter()
    model, loading_info = ProjectedSwinForImageClassification.from_pretrained(
        weights, local_files_only=True, use_safetensors=True, torch_dtype=dtype,
        output_loading_info=True,
    )
    incomplete = {
        key: loading_info.get(key, [])
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        if loading_info.get(key)
    }
    if incomplete:
        raise RuntimeError(f"Checkpoint does not match Swin-Base IN22K projected to ImageNet-1K: {incomplete}")
    if model.config.num_labels != 999:
        raise ValueError("Expected the verified 999-class projection head.")
    model.eval().to(device=device)
    torch.musa.synchronize(device)
    print(f"Checkpoint loaded in {perf_counter() - load_start:.2f}s.", flush=True)

    torch.musa.reset_peak_memory_stats(device)
    update_status(run_dir, phase="inference")
    def report_progress(processed):
        update_status(run_dir, completed_images=processed)

    partial = run_dir / "predictions.jsonl.partial"
    with partial.open("w", encoding="utf-8") as output:
        stats = evaluate(
            model, loader, device, dtype, args.warmup_batches, output, dataset.synsets,
            progress=report_progress,
        )
    partial.rename(run_dir / "predictions.jsonl")
    update_status(run_dir, phase="scoring")
    scoring_start = perf_counter()
    scored = score_run(
        run_dir, dataset, model.config, PROJECT_DIR,
        native_execution={
            "entry_point": str(MODEL_DIR / "inference.py"),
            "device": str(device),
            "precision": args.precision,
            "visible_gpu_count": 1,
            "checkpoint_revision": CHECKPOINT_REVISION,
        },
    )
    scoring_seconds = perf_counter() - scoring_start
    official_metrics = scored["metrics"]
    for name, count_key in (("top1_accuracy", "top1_correct"), ("top5_accuracy", "top5_correct")):
        if abs(official_metrics[name] - stats[count_key] / stats["images"]) > 1e-12:
            raise RuntimeError(f"Native predictions disagree with project scoring for {name}.")
    count = stats["images"]
    summary = {
        "model": "microsoft/swin-base-patch4-window7-224-in22k",
        "checkpoint_revision": CHECKPOINT_REVISION,
        "dataset": "ILSVRC/imagenet-1k",
        "split": "validation",
        "image_dir": str(dataset.image_dir),
        "manifest_images": dataset.manifest_count,
        "device": str(device),
        "device_name": device_name,
        "musa_visible_devices": os.environ.get("MUSA_VISIBLE_DEVICES"),
        "visible_gpu_count": torch.musa.device_count(),
        "precision": args.precision,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "torch_version": torch.__version__,
        "torch_musa_version": version("torch-musa"),
        "transformers_version": version("transformers"),
        "input_size": [3, 224, 224],
        "native_classes": 21841,
        "evaluation_classes": 999,
        "excluded_imagenet1k_class": {"id":850,"name":"teddy bear","images":50,"reason":"official mapping targets chemise in model config"},
        "evaluation_protocol": "Official map22kto1k projection before ranking; subset-conditional probabilities; exclude ambiguous class 850",
        "mapping_sha256": "4fff66d6f337db6dd0b41d1b6c863e617f9400d37892df630eecfcfa50131aab",
        "images": count,
        "top1_correct": stats["top1_correct"],
        "top5_correct": stats["top5_correct"],
        "top1_accuracy_pct": 100 * official_metrics["top1_accuracy"],
        "top5_accuracy_pct": 100 * official_metrics["top5_accuracy"],
        "warmup_batches": args.warmup_batches,
        "elapsed_seconds": stats["elapsed_seconds"],
        "images_per_second": count / stats["elapsed_seconds"],
        "forward_total_seconds": stats["forward_seconds"],
        "mean_forward_ms_per_image": 1000 * stats["forward_seconds"] / count,
        "timing_note": "GPU-synchronized forward timing excludes warmup; elapsed time includes warmup, data loading and output.",
        "peak_allocated_gib": torch.musa.max_memory_allocated(device) / 1024**3,
        "predictions": "predictions.jsonl",
        "scoring_seconds": scoring_seconds,
        "metrics": "standardized_classification/metrics.json",
        "evaluation_summary": "evaluation_summary.json",
        "log": "run.log",
        "status": "status.json",
        "run_record": "run_record.json",
    }
    report = json.dumps(summary, ensure_ascii=False, indent=2)
    staged = run_dir / "summary.json.partial"
    staged.write_text(report + "\n", encoding="utf-8")
    staged.rename(run_dir / "summary.json")
    print(report, flush=True)



if __name__ == "__main__":
    raise SystemExit(main())
