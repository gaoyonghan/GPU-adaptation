#!/usr/bin/env python3
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import torch
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, ResNetForImageClassification

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parents[3]
CHECKPOINT_REVISION = "c2bf50f68263a35f102eb5c84ca91fc7352ceff3"
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}

sys.path.insert(0, str(MODEL_DIR / "inference"))
from imagenet_eval import ImageNetValidation, evaluate


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate microsoft/resnet-101 on ImageNet-1K with one MUSA GPU."
    )
    parser.add_argument("--input", type=Path, default=PROJECT_DIR / "dataset/imagenet-1k/val")
    parser.add_argument("--result-dir", type=Path, default=MODEL_DIR / "result")
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--precision", choices=tuple(DTYPES), default="float32")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--warmup-batches", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Evaluate only the first N manifest rows.")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive integers.")
    if args.num_workers < 0 or args.warmup_batches < 0:
        parser.error("--num-workers and --warmup-batches must be nonnegative.")

    weights = MODEL_DIR / "weights"
    required = ("config.json", "preprocessor_config.json", "pytorch_model.bin")
    if any(not (weights / name).is_file() for name in required):
        parser.error("Download weights first with inference/download_weights.py.")

    import torch_musa  # Registers the MUSA backend.

    device = torch.device(args.device)
    if device.type != "musa" or device.index not in (None, 0):
        parser.error("Use --device musa:0 with one selected physical S5000 GPU.")
    if torch.musa.device_count() != 1 or not torch.musa.is_available():
        parser.error("Set MUSA_VISIBLE_DEVICES to exactly one physical GPU index.")

    dtype = DTYPES[args.precision]
    processor = AutoImageProcessor.from_pretrained(
        weights, local_files_only=True, use_fast=False
    )
    dataset = ImageNetValidation(args.input, processor, args.limit)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        multiprocessing_context="spawn" if args.num_workers else None,
    )
    device_name = torch.musa.get_device_name(device)
    print(f"Using {device_name} ({device}, {args.precision}); images: {len(dataset):,}.", flush=True)
    load_start = perf_counter()
    model, loading_info = ResNetForImageClassification.from_pretrained(
        weights, local_files_only=True, use_safetensors=False, torch_dtype=dtype,
        output_loading_info=True,
    )
    incomplete = {
        key: loading_info.get(key, [])
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        if loading_info.get(key)
    }
    if incomplete:
        raise RuntimeError(f"Checkpoint does not match ResNet-101: {incomplete}")
    if model.config.num_labels != 1000:
        raise ValueError("Expected the ImageNet-1K 1,000-class classification head.")
    model.eval().to(device=device)
    torch.musa.synchronize(device)
    print(f"Checkpoint loaded in {perf_counter() - load_start:.2f}s.", flush=True)

    torch.musa.reset_peak_memory_stats(device)
    result_root = args.result_dir.resolve()
    result_root.mkdir(parents=True, exist_ok=True)
    prefix = "smoke_" if args.limit is not None else "imagenet_val_"
    run_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=result_root))
    print(f"Results: {run_dir}", flush=True)
    partial = run_dir / "predictions.jsonl.partial"
    with partial.open("w", encoding="utf-8") as output:
        stats = evaluate(model, loader, device, dtype, args.warmup_batches, output, dataset.synsets)
    partial.rename(run_dir / "predictions.jsonl")
    count = stats["images"]
    summary = {
        "model": "microsoft/resnet-101",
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
        "images": count,
        "top1_correct": stats["top1_correct"],
        "top5_correct": stats["top5_correct"],
        "top1_accuracy_pct": 100 * stats["top1_correct"] / count,
        "top5_accuracy_pct": 100 * stats["top5_correct"] / count,
        "warmup_batches": args.warmup_batches,
        "elapsed_seconds": stats["elapsed_seconds"],
        "images_per_second": count / stats["elapsed_seconds"],
        "forward_total_seconds": stats["forward_seconds"],
        "mean_forward_ms_per_image": 1000 * stats["forward_seconds"] / count,
        "timing_note": "GPU-synchronized forward timing excludes warmup; elapsed time includes warmup, data loading and output.",
        "peak_allocated_gib": torch.musa.max_memory_allocated(device) / 1024**3,
        "predictions": "predictions.jsonl",
    }
    report = json.dumps(summary, ensure_ascii=False, indent=2)
    staged = run_dir / "summary.json.partial"
    staged.write_text(report + "\n", encoding="utf-8")
    staged.rename(run_dir / "summary.json")
    print(report, flush=True)


if __name__ == "__main__":
    main()
