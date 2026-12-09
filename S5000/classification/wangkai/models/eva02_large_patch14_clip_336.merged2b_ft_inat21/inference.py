#!/usr/bin/env python3
"""Single-GPU inference and project scoring for the original 10000-species classifier on the PlantNet overlap subset."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
from time import perf_counter

sys.dont_write_bytecode = True
import torch
from torch.utils.data import DataLoader


MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parents[3]
MODEL_ID = "timm/eva02_large_patch14_clip_336.merged2b_ft_inat21"
CHECKPOINT_REVISION = "e3840d8ba7d93092d9c23dfb02b5df5d30917f79"

sys.path.insert(0, str(MODEL_DIR / "inference"))
from plantnet_eval import PlantNetDataset, evaluate, QUALIFICATION
from native_runtime import Processor as AutoImageProcessor, Classifier as NativeClassifier, read_config
from output_format import score_run
from run_record import capture_output, resolve_result_dir, timestamp, update_status, write_json


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate timm/eva02_large_patch14_clip_336.merged2b_ft_inat21 on the local PlantNet 22-species overlap subset with one MUSA GPU."
    )
    parser.add_argument("--input", type=Path, default=PROJECT_DIR / "dataset/bioclip_meta_album/plantnet",
                        help="Local PlantNet Meta-Album image root.")
    parser.add_argument("--split", choices=("local_plantnet_22_species_overlap",), default="local_plantnet_22_species_overlap")
    parser.add_argument("--result-dir", type=Path, default=MODEL_DIR / "result")
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--precision", choices=("float32",), default="float32")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--warmup-batches", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Smoke test: evaluate only the first N manifest rows.")
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"),
                        help="Download endpoint used only if a pinned model file is missing.")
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
    prefix = "smoke_" if args.limit is not None else "plantnet_overlap_"
    run_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=result_root))
    write_json(run_dir / "run_record.json", {
        "model": MODEL_ID,
        "checkpoint_revision": CHECKPOINT_REVISION,
        "started_at": timestamp(),
        "python": sys.executable,
        "argv": [sys.executable, *sys.argv],
        "pid": os.getpid(),
        "options": {key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()},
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
            update_status(run_dir, state="failed", finished_at=timestamp(), exit_code=1,
                          error_type=type(error).__name__, error=str(error))
            return 1
        update_status(run_dir, state="completed", phase="completed",
                      finished_at=timestamp(), exit_code=0)
    return 0


def run_inference(args, run_dir):
    # Keep model preparation in the unified entry. The downloader verifies pinned
    # hashes and reuses intact files; normal evaluation does not need the network.
    update_status(run_dir, phase="checking_weights")
    subprocess.run([
        sys.executable, "-I", "-B", str(MODEL_DIR / "inference/download_weights.py"),
        "--endpoint", args.endpoint,
    ], check=True)
    weights = MODEL_DIR / "weights"
    processor = AutoImageProcessor.from_pretrained(weights, local_files_only=True, use_fast=False)
    dataset_start = perf_counter()
    dataset = PlantNetDataset(args.input, processor, read_config(weights)["label_names"], args.limit)

    dataset.save_manifest(run_dir)
    dataset_preparation_seconds = perf_counter() - dataset_start

    import torch_musa  # Register the MUSA backend before creating its device.
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False
    device = torch.device(args.device)
    if device.type != "musa" or device.index not in (None, 0):
        raise ValueError("Use --device musa:0 after selecting one physical S5000 GPU.")
    if not torch.musa.is_available() or torch.musa.device_count() != 1:
        raise ValueError("Set MUSA_VISIBLE_DEVICES to exactly one physical GPU index.")

    dtype = torch.float32
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        multiprocessing_context="spawn" if args.num_workers else None,
    )
    device_name = torch.musa.get_device_name(device)
    print(f"Using {device_name} ({device}, {args.precision}); split: {args.split}; images: {len(dataset):,}.",
          flush=True)
    update_status(run_dir, phase="loading_model", total_images=len(dataset),
                  device=str(device), precision=args.precision)
    load_start = perf_counter()
    model, loading_info = NativeClassifier.from_pretrained(
        weights, local_files_only=True, use_safetensors=True, torch_dtype=dtype,
        output_loading_info=True, attn_implementation="eager",
    )
    incomplete = {
        key: loading_info.get(key, [])
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        if loading_info.get(key)
    }
    if incomplete:
        raise RuntimeError(f"Checkpoint does not match the native EVA02 iNaturalist model: {incomplete}")
    model.eval().to(device=device)
    torch.musa.synchronize(device)
    print(f"Checkpoint loaded in {perf_counter() - load_start:.2f}s.", flush=True)
    torch.musa.reset_peak_memory_stats(device)
    update_status(run_dir, phase="inference")

    def report_progress(processed):
        update_status(run_dir, completed_images=processed)

    partial = run_dir / "predictions.jsonl.partial"
    with partial.open("w", encoding="utf-8") as output:
        stats = evaluate(model, loader, device, dtype, args.warmup_batches, output,
                         progress=report_progress)
    partial.replace(run_dir / "predictions.jsonl")
    update_status(run_dir, phase="scoring")
    scoring_start = perf_counter()
    scored = score_run(
        run_dir, dataset, model.config, PROJECT_DIR,
        native_execution={
            "entry_point": str(MODEL_DIR / "inference.py"),
            "device": str(device),
            "precision": args.precision,
            "visible_gpu_count": 1,
            "tf32_enabled": False,
            "attention_implementation": "eager",
            "checkpoint_revision": CHECKPOINT_REVISION,
            "native_logits_shape": [None, model.config.num_labels],
        },
    )
    scoring_seconds = perf_counter() - scoring_start
    metrics = scored["metrics"]
    for name, key in (("top1_accuracy", "top1_correct"), ("top5_accuracy", "top5_correct")):
        if abs(metrics[name] - stats[key] / stats["images"]) > 1e-12:
            raise RuntimeError(f"Native counts disagree with public scoring for {name}.")
    count = stats["images"]
    summary = {
        "model": MODEL_ID,
        "checkpoint_revision": CHECKPOINT_REVISION,
        "dataset": "bioclip_meta_album/plantnet",
        "dataset_revision": dataset.revision,
        "split": args.split,
        "image_dir": str(dataset.image_dir),
        "ground_truth_manifest": str(dataset.label_path),
        "manifest_sha256": dataset.manifest_sha256,
        "manifest_images": dataset.manifest_count,
        "class_count": model.config.num_labels,
        "is_full_subset": args.limit is None,
        "qualification": QUALIFICATION,
        "tf32_enabled": False,
        "attention_implementation": "eager",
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
        "timm_version": version("timm"),
        "safetensors_version": version("safetensors"),
        "input_size": [3, 336, 336],
        "preprocessing": processor.data_config,
        "images": count,
        "top1_correct": stats["top1_correct"],

        "top1_accuracy_pct": 100 * metrics["top1_accuracy"],
        "public_metrics": metrics,
        "top5_accuracy_pct": 100 * metrics["top5_accuracy"],
        "top5_correct": stats["top5_correct"],
        "warmup_batches": args.warmup_batches,
        "elapsed_seconds": stats["elapsed_seconds"],
        "images_per_second": count / stats["elapsed_seconds"],
        "forward_total_seconds": stats["forward_seconds"],
        "mean_forward_ms_per_image": 1000 * stats["forward_seconds"] / count,
        "timing_note": "GPU-synchronized forward timing excludes warmup; elapsed time includes warmup, batch preparation and prediction output; dataset loading, image and source CSV checksum verification occur before timing; scoring time is separate.",
        "peak_allocated_gib": torch.musa.max_memory_allocated(device) / 1024**3,
        "predictions": "predictions.jsonl",
        "scoring_seconds": scoring_seconds,
        "dataset_preparation_seconds": dataset_preparation_seconds,
        "metrics": "standardized_classification/metrics.json",
        "evaluation_summary": "evaluation_summary.json",
        "log": "run.log",
        "status": "status.json",
        "run_record": "run_record.json",
    }
    write_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
