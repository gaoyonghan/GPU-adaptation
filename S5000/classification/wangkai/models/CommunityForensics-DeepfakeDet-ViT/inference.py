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
from transformers import AutoImageProcessor, ViTForImageClassification
from types import SimpleNamespace

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parents[3]
BINARY_CONFIG = SimpleNamespace(num_labels=2, id2label={0:"REAL",1:"FAKE"})

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}

sys.path.insert(0, str(MODEL_DIR / "inference"))
from download_weights import FILES, REVISION, matches
from cifake_data import CIFAKEParquet
from output_format import score_run
from run_record import capture_output, resolve_result_dir, timestamp, update_status, write_json


@torch.inference_mode()
def predict(model, loader, device, dtype, warmup_batches, output, run_dir):
    processed = correct = batches = 0
    forward_seconds = 0.0
    next_report = 1000
    started = perf_counter()
    for pixels, targets, sample_ids, source_labels in loader:
        pixels = pixels.to(device=device, dtype=dtype)
        if batches == 0:
            for _ in range(warmup_batches):
                model(pixel_values=pixels).logits
        torch.musa.synchronize(device)
        forward_started = perf_counter()
        logits = model(pixel_values=pixels).logits
        torch.musa.synchronize(device)
        forward_seconds += perf_counter() - forward_started

        logits = logits.float().cpu()
        if logits.shape != (len(sample_ids), 1) or not torch.isfinite(logits).all().item():
            raise RuntimeError(f"Unexpected or nonfinite logits after {processed} samples.")
        fake_probs = torch.sigmoid(logits[:,0])
        scores, indices = torch.stack((1-fake_probs, fake_probs),dim=1).sort(dim=1, descending=True, stable=True)
        for sample_id, target, source, ids, values in zip(
            sample_ids, targets.tolist(), source_labels.tolist(), indices.tolist(), scores.tolist()
        ):
            correct += ids[0] == target
            output.write(json.dumps({
                "image": sample_id,
                "ground_truth_id": target,
                "source_label_id": source,
                "fake_probability": values[ids.index(1)],
                "topk": [
                    {"id": idx, "label": BINARY_CONFIG.id2label[idx], "score": score}
                    for idx, score in zip(ids, values)
                ],
            }, ensure_ascii=False) + "\n")
        processed += len(sample_ids)
        batches += 1
        if batches == 1 or processed >= next_report or processed == len(loader.dataset):
            output.flush()
            update_status(run_dir, completed_images=processed)
            elapsed = perf_counter() - started
            print(f"Processed {processed:,}/{len(loader.dataset):,} images ({processed / elapsed:.1f} img/s).",
                  flush=True)
            next_report = (processed // 1000 + 1) * 1000
    if processed != len(loader.dataset):
        raise RuntimeError(f"Predicted {processed} of {len(loader.dataset)} selected images.")
    loader.dataset.verify_sources_unchanged()
    return {
        "images": processed,
        "top1_correct": correct,
        "batches": batches,
        "forward_seconds": forward_seconds,
        "elapsed_seconds": perf_counter() - started,
    }


def run_inference(args, run_dir):
    import torch_musa

    device = torch.device(args.device)
    if device.type != "musa" or device.index not in (None, 0):
        raise ValueError("Select one physical GPU and use --device musa:0.")
    if not torch.musa.is_available() or torch.musa.device_count() != 1:
        raise ValueError("Set MUSA_VISIBLE_DEVICES to one physical S5000 GPU index.")

    weights = MODEL_DIR / "weights"
    for name, (size, digest) in FILES.items():
        if not matches(weights / name, size, digest):
            raise ValueError(f"Missing or unverified weight file: {name}")
    dtype = DTYPES[args.precision]
    device_name = torch.musa.get_device_name(device)
    print(f"Using {device_name} ({device}, {args.precision}).", flush=True)
    update_status(run_dir, phase="preparing_data", device=str(device), precision=args.precision)
    preparation_started = perf_counter()
    processor = AutoImageProcessor.from_pretrained(weights, local_files_only=True, use_fast=False)
    if processor.__class__.__name__ != "CLIPImageProcessor" or processor.size != {"shortest_edge":440} or not processor.do_center_crop or processor.crop_size != {"height":384,"width":384}:
        raise ValueError("Incorrect processor: require CLIP resize-shortest440 and center-crop384")
    dataset = CIFAKEParquet(args.input, processor, args.limit)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, num_workers=args.num_workers,
        multiprocessing_context="spawn" if args.num_workers else None,
    )
    preparation_seconds = perf_counter() - preparation_started
    write_json(run_dir / "dataset_manifest.json", {
        "input": str(dataset.data_dir),
        "available_rows": dataset.total_rows,
        "selected_rows": len(dataset),
        "sources": dataset.sources,
        "source_label_counts": dict(dataset.source_counts),
        "mapped_label_counts": dict(dataset.mapped_counts),
        "mapping": dataset.mapping,
    })
    print(f"Selected {len(dataset):,} of {dataset.total_rows:,} labeled images.", flush=True)

    update_status(run_dir, phase="loading_model", total_images=len(dataset))
    load_started = perf_counter()
    model, loading_info = ViTForImageClassification.from_pretrained(
        weights, local_files_only=True, use_safetensors=True, torch_dtype=dtype,
        attn_implementation="eager", output_loading_info=True,
    )
    incomplete = {
        name: loading_info.get(name, [])
        for name in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        if loading_info.get(name)
    }
    if incomplete:
        raise RuntimeError(f"Checkpoint does not match ViT: {incomplete}")
    if (model.config.num_labels, model.config.num_attention_heads, model.config.intermediate_size, model.config.hidden_size) != (1,6,1536,384):
        raise ValueError("Expected the corrected single-logit ViT-Small checkpoint")
    model.eval().to(device=device)
    torch.musa.synchronize(device)
    model_load_seconds = perf_counter() - load_started
    torch.musa.reset_peak_memory_stats(device)

    update_status(run_dir, phase="inference")
    partial = run_dir / "predictions.jsonl.partial"
    with partial.open("w", encoding="utf-8") as output:
        stats = predict(model, loader, device, dtype, args.warmup_batches, output, run_dir)
    partial.rename(run_dir / "predictions.jsonl")
    update_status(run_dir, phase="scoring")
    scoring_started = perf_counter()
    scored = score_run(
        run_dir, dataset, BINARY_CONFIG, PROJECT_DIR,
        native_execution={
            "entry_point": str(MODEL_DIR / "inference.py"),
            "device": str(device),
            "precision": args.precision,
            "visible_gpu_count": torch.musa.device_count(),
            "checkpoint_revision": REVISION,
        },
    )
    scoring_seconds = perf_counter() - scoring_started
    metrics = scored["metrics"]
    if abs(metrics["top1_accuracy"] - stats["top1_correct"] / stats["images"]) > 1e-12:
        raise RuntimeError("Native accuracy disagrees with the public evaluator.")
    summary = {
        "model": "buildborderless/CommunityForensics-DeepfakeDet-ViT",
        "checkpoint_revision": REVISION,
        "dataset": "CIFAKE",
        "qualification": dataset.mapping["qualification"],
        "label_mapping": dataset.mapping,
        "device": str(device),
        "device_name": device_name,
        "musa_visible_devices": os.environ.get("MUSA_VISIBLE_DEVICES"),
        "visible_gpu_count": torch.musa.device_count(),
        "precision": args.precision,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "versions": {
            name: version(name)
            for name in ("torch", "torch-musa", "transformers", "pillow", "pyarrow", "scikit-learn")
        },
        "images": stats["images"],
        "available_rows": dataset.total_rows,
        "source_label_counts": dict(dataset.source_counts),
        "mapped_label_counts": dict(dataset.mapped_counts),
        "top1_accuracy_pct": 100 * metrics["top1_accuracy"],
        "macro_f1": metrics["macro_f1_over_evaluated_target_classes"],
        "metrics": metrics,
        "metric_status": scored["metric_status"],
        "binary_metrics": json.loads((run_dir / "binary_metrics.json").read_text()),
        "input_size": [3,384,384],
        "image_processor": processor.to_dict(),
        "decision_rule": "P(FAKE)=sigmoid(single logit); FAKE iff P>0.5",
        "preparation_seconds": preparation_seconds,
        "model_load_seconds": model_load_seconds,
        "warmup_batches": args.warmup_batches,
        "elapsed_seconds": stats["elapsed_seconds"],
        "images_per_second": stats["images"] / stats["elapsed_seconds"],
        "forward_total_seconds": stats["forward_seconds"],
        "mean_forward_ms_per_image": 1000 * stats["forward_seconds"] / stats["images"],
        "mean_forward_ms_per_batch": 1000 * stats["forward_seconds"] / stats["batches"],
        "scoring_seconds": scoring_seconds,
        "timing_note": "Forward timing synchronizes MUSA and excludes warmup. Loop elapsed time includes warmup, data loading and prediction writes.",
        "peak_allocated_gib": torch.musa.max_memory_allocated(device) / 1024**3,
        "metrics_file": "standardized_classification/metrics.json",
        "predictions": "predictions.jsonl",
        "evaluation_summary": "evaluation_summary.json",
        "log": "run.log",
        "status": "status.json",
        "run_record": "run_record.json",
    }
    write_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run CIFAKE inference and public scoring on one S5000 GPU.")
    parser.add_argument("--input", type=Path, default=PROJECT_DIR / "dataset/CIFAKE")
    parser.add_argument("--result-dir", type=Path, default=MODEL_DIR / "result")
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--precision", choices=tuple(DTYPES), default="float32")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--warmup-batches", type=int, default=2)
    parser.add_argument("--limit", type=int, help="Process at most the first N source rows.")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive.")
    if args.num_workers < 0 or args.warmup_batches < 0:
        parser.error("--num-workers and --warmup-batches must be nonnegative.")
    try:
        result_root = resolve_result_dir(MODEL_DIR, args.result_dir)
    except ValueError as error:
        parser.error(str(error))
    result_root.mkdir(parents=True, exist_ok=True)
    prefix = "smoke_" if args.limit is not None else "cifake_test_"
    run_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=result_root))
    write_json(run_dir / "run_record.json", {
        "model": "buildborderless/CommunityForensics-DeepfakeDet-ViT",
        "checkpoint_revision": REVISION,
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


if __name__ == "__main__":
    raise SystemExit(main())
