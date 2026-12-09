#!/usr/bin/env python3
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

from safetensors.torch import load_file
import timm
from timm.data import create_transform, resolve_model_data_config
import torch
from torch.utils.data import DataLoader

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parents[3]
MODEL_ID = "timm/eva02_large_patch14_448.mim_m38m_ft_in22k_in1k"
CHECKPOINT_REVISION = "fae13da496eea422cb162dfdb693dc125b68f04d"
DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float16": torch.float16}

sys.path.insert(0, str(MODEL_DIR / "inference"))
from imagenet_eval import ImageNetValidation, evaluate


def load_model(device, dtype):
    weights = MODEL_DIR / "weights"
    config = json.loads((weights / "config.json").read_text(encoding="utf-8"))
    if config["num_classes"] != 1000:
        raise ValueError("Expected the ImageNet-1K classifier.")
    checkpoint = weights / "model.safetensors"
    start = perf_counter()
    print(f"Loading {checkpoint}", flush=True)
    model = timm.create_model(
        config["architecture"],
        pretrained=False,
        pretrained_cfg=config["pretrained_cfg"],
        num_classes=config["num_classes"],
        global_pool=config["global_pool"],
        **config.get("model_args", {}),
    )
    model.load_state_dict(load_file(checkpoint, device="cpu"), strict=True)
    model.eval().to(device=device, dtype=dtype)
    torch.musa.synchronize(device)
    print(f"Checkpoint loaded in {perf_counter() - start:.2f}s.", flush=True)
    return model


def main():
    parser = argparse.ArgumentParser(description="Evaluate EVA-02 Large on ImageNet-1K with one MUSA GPU.")
    parser.add_argument("--input", type=Path, default=PROJECT_DIR / "dataset" / "imagenet-1k" / "val",
                        help="Directory of validation JPEGs next to hf_labels.csv and imagenet1k_synsets.txt.")
    parser.add_argument("--result-dir", type=Path, default=MODEL_DIR / "result")
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--precision", choices=tuple(DTYPES), default="bfloat16")
    parser.add_argument("--warmup-batches", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Evaluate only the first N manifest rows.")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive integers.")
    if args.num_workers < 0 or args.warmup_batches < 0:
        parser.error("--num-workers and --warmup-batches must be nonnegative.")

    import torch_musa  # Registers the MUSA backend.

    device = torch.device(args.device)
    if device.type != "musa" or device.index not in (None, 0):
        parser.error("Use --device musa:0 with one visible S5000 GPU.")
    if torch.musa.device_count() != 1:
        parser.error("Set MUSA_VISIBLE_DEVICES to exactly one physical GPU index.")
    dtype = DTYPES[args.precision]
    device_name = torch.musa.get_device_name(device)
    print(f"Using {device_name} ({device}, {args.precision}).", flush=True)

    model = load_model(device, dtype)
    data_config = resolve_model_data_config(model)
    if tuple(data_config["input_size"]) != (3, 448, 448):
        raise RuntimeError(f"Unexpected checkpoint input size: {data_config['input_size']}")
    transform = create_transform(**data_config, is_training=False)
    dataset = ImageNetValidation(args.input, transform, args.limit)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        multiprocessing_context="spawn" if args.num_workers else None,
    )
    print(f"Evaluation images: {len(dataset):,}; transform: {data_config}.", flush=True)

    torch.musa.reset_peak_memory_stats(device)
    result_root = args.result_dir.resolve()
    result_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="imagenet_val_", dir=result_root))
    print(f"Results: {run_dir}", flush=True)

    partial = run_dir / "predictions.jsonl.partial"
    with partial.open("w", encoding="utf-8") as output:
        correct1, correct5, forward_seconds, elapsed = evaluate(
            model, loader, device, dtype, args.warmup_batches, output, dataset.synsets,
        )
    partial.rename(run_dir / "predictions.jsonl")
    count = len(dataset)
    summary = {
        "model": MODEL_ID,
        "checkpoint_revision": CHECKPOINT_REVISION,
        "timm_version": timm.__version__,
        "torch_version": torch.__version__,
        "torch_musa_version": version("torch-musa"),
        "dataset": "ILSVRC/imagenet-1k",
        "split": "validation",
        "image_dir": str(dataset.image_dir),
        "images": count,
        "manifest_images": dataset.manifest_count,
        "device": str(device),
        "device_name": device_name,
        "musa_visible_devices": os.environ.get("MUSA_VISIBLE_DEVICES"),
        "precision": args.precision,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "data_config": data_config,
        "top1_correct": correct1,
        "top5_correct": correct5,
        "top1_accuracy_pct": 100 * correct1 / count,
        "top5_accuracy_pct": 100 * correct5 / count,
        "warmup_batches": args.warmup_batches,
        "elapsed_seconds": elapsed,
        "images_per_second": count / elapsed,
        "forward_total_seconds": forward_seconds,
        "mean_forward_ms_per_image": 1000 * forward_seconds / count,
        "peak_allocated_gib": torch.musa.max_memory_allocated(device) / 1024**3,
        "predictions": "predictions.jsonl",
    }
    report = json.dumps(summary, ensure_ascii=False, indent=2)
    temporary_summary = run_dir / "summary.json.partial"
    temporary_summary.write_text(report + "\n", encoding="utf-8")
    temporary_summary.rename(run_dir / "summary.json")
    print(report, flush=True)


if __name__ == "__main__":
    main()
