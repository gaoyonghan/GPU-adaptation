#!/usr/bin/env python3
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback
from time import perf_counter

import torch
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, Dinov2ForImageClassification

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parents[3]
CHECKPOINT_REVISION = "96253b3322eb2ef178270bb22bf7bfb71354e312"
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}

sys.path.insert(0, str(MODEL_DIR / "inference"))
from isic_data import ISICTest
from indoor_eval import evaluate
from output_format import score_run
from run_record import capture_output, resolve_result_dir, timestamp, update_status, write_json


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate DINOv2 SkinDisease on the ISIC2018 five-class test subset using one MUSA GPU."
    )
    parser.add_argument("--input", type=Path, default=PROJECT_DIR / "dataset/ISIC2018")
    parser.add_argument("--result-dir", type=Path, default=MODEL_DIR / "result")
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--precision", choices=tuple(DTYPES), default="float32")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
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
    prefix = "smoke_" if args.limit is not None else "isic2018_subset_"
    run_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=result_root))
    write_json(run_dir / "run_record.json", {
        "model": "Jayanth2002/dinov2-base-finetuned-SkinDisease",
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
    required = ("config.json", "preprocessor_config.json", "pytorch_model.bin")
    if any(not (weights / name).is_file() for name in required):
        raise ValueError("Download weights first with inference/download_weights.py.")

    from download_weights import FILES, matches
    for name, (size, digest) in FILES.items():
        if not matches(weights / name, size, digest):
            raise RuntimeError(f"Missing or modified checkpoint: {name}")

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
    dataset = ISICTest(args.input, processor, args.limit)
    if args.limit is None and dataset.total_rows != 1252:
        raise ValueError("Expected the 1252-image ISIC2018 five-class subset.")
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        multiprocessing_context="spawn" if args.num_workers else None,
    )
    device_name = torch.musa.get_device_name(device)
    print(f"Using {device_name} ({device}, {args.precision}); images: {len(dataset):,}.", flush=True)
    update_status(run_dir, phase="loading_model", total_images=len(dataset), device=str(device), precision=args.precision)
    load_start = perf_counter()
    model, loading_info = Dinov2ForImageClassification.from_pretrained(
        weights, local_files_only=True, use_safetensors=False, weights_only=True, torch_dtype=dtype,
        attn_implementation="eager", output_loading_info=True,
    )
    incomplete = {
        key: loading_info.get(key, [])
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        if loading_info.get(key)
    }
    if incomplete:
        raise RuntimeError(f"Checkpoint does not match DINOv2 SkinDisease: {incomplete}")
    if model.config.num_labels != 31:
        raise ValueError("Expected the 31-class SkinDisease classification head.")
    expected_labels = json.loads((weights / "config.json").read_text())["id2label"]
    if {str(i):name for i,name in model.config.id2label.items()} != expected_labels:
        raise ValueError("Checkpoint label order changed")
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
            model, loader, device, dtype, args.warmup_batches, output, 
            progress=report_progress,
        )
    partial.rename(run_dir / "predictions.jsonl")
    dataset.verify_sources_unchanged()
    write_json(run_dir / "dataset_manifest.json", {"sources":dataset.sources,"source_rows":dataset.available_rows,"eligible_rows":dataset.total_rows,"excluded_counts":dataset.excluded_counts,"source_class_names":dataset.target_names,"label_mapping":dataset.mapping,"source_counts":dict(dataset.source_counts),"selected_counts":dict(dataset.mapped_counts),"model_classes":model.config.id2label,"qualification":"All six outputs retained; Laundry room absent in ground truth; training overlap unknown."})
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
        "model": "Jayanth2002/dinov2-base-finetuned-SkinDisease",
        "checkpoint_revision": CHECKPOINT_REVISION,
        "dataset": "ISIC2018 Task3 five-class subset",
        "split": "official test subset",
        "image_dir": str(dataset.image_dir),
        "manifest_images": dataset.total_rows,
        "metrics_detail": official_metrics,
        "qualification": "1252 ISIC2018 test images from MEL/NV/BCC/DF/VASC; all 31 model outputs retained; AKIEC/BKL excluded; training overlap unknown.",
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
        "image_processor": processor.to_dict(),
        "attention_implementation": "eager",
        "source_rows": dataset.available_rows,
        "excluded_counts": dataset.excluded_counts,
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
