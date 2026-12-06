"""Run FP32 inference and publish an offline scoring bundle."""

import csv
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from inference.data import CheXpertValidation
from inference.device import initialize


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def run(args, model_id, labels, schema, load_model, uncertain_to_zero):
    device, api = initialize(args.device)
    model, transform, preprocessing = load_model(args.weights)
    model = model.float().to(device).eval()
    dataset = CheXpertValidation(
        args.dataset_root, labels, transform, args.max_samples, uncertain_to_zero
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
        multiprocessing_context="spawn" if args.num_workers else None,
    )
    out = args.output_root
    out.mkdir(parents=True, exist_ok=False)
    bundle = out / "scoring_bundle"
    bundle.mkdir()
    write_json(
        out / "inference_output.json", {"state": "running", "task": "classification"}
    )

    predictions, logits_batches, timings = [], [], []
    try:
        with torch.inference_mode():
            warm = torch.stack(
                [dataset[i][0] for i in range(min(args.batch_size, len(dataset)))]
            )
            warm = warm.to(device)
            for _ in range(args.warmup_steps):
                model(warm)
            api.synchronize(device)
            del warm
            api.reset_peak_memory_stats(device)
            start = time.perf_counter()
            for pixels, indices in loader:
                pixels = pixels.to(device)
                api.synchronize(device)  # Exclude the host-to-device transfer.
                begin, end = api.Event(enable_timing=True), api.Event(
                    enable_timing=True
                )
                begin.record()
                logits = model(pixels)
                end.record()
                end.synchronize()
                milliseconds = begin.elapsed_time(end)
                if (
                    tuple(logits.shape) != (len(indices), len(labels))
                    or not torch.isfinite(logits).all()
                ):
                    raise ValueError(f"Invalid logits: {tuple(logits.shape)}")
                probabilities = logits.sigmoid().cpu().tolist()
                logits_batches.append(logits.cpu().numpy())
                timings.append(
                    {"sample_count": len(indices), "forward_ms": milliseconds}
                )
                for index, probability in zip(indices.tolist(), probabilities):
                    predictions.append(
                        {
                            "sample_id": dataset.samples[index]["sample_id"],
                            "probabilities": probability,
                            "prediction": [int(value > 0.5) for value in probability],
                        }
                    )
                print(f"Inference {len(predictions)}/{len(dataset)}", flush=True)
            wall_seconds = time.perf_counter() - start

        if len(predictions) != len(dataset):
            raise RuntimeError(
                "Incomplete inference; refusing to publish a completed bundle"
            )
        np.save(out / "logits.npy", np.concatenate(logits_batches))
        write_json(
            bundle / "annotations.json",
            {
                "labels": [{"id": i, "name": name} for i, name in enumerate(labels)],
                "samples": dataset.samples,
            },
        )
        write_json(bundle / "predictions.json", predictions)
        write_json(
            bundle / "protocol.json",
            {
                "schema": schema,
                "task": "multi_label_classification",
                "scoring_ready": True,
                "model": {"id": model_id, "weights": str(args.weights)},
                "dataset": {
                    "name": "CheXpert-v1.0-small",
                    "split": "valid.csv",
                    "root": str(args.dataset_root),
                    "full_split_count": dataset.full_count,
                    "scope": (
                        "full_validation"
                        if len(dataset) == dataset.full_count
                        else "debug_subset"
                    ),
                    "csv_sha256": hashlib.sha256(
                        (args.dataset_root / "valid.csv").read_bytes()
                    ).hexdigest(),
                },
                "preprocessing": preprocessing,
                "evaluation": {
                    "threshold": 0.5,
                    "comparison": "strict_greater",
                    "missing_gt": "zero",
                    "uncertain_gt": "zero" if uncertain_to_zero else "reject",
                    "auc_single_class": "unavailable",
                },
                "prediction_count": len(predictions),
                "completed_sample_ids": [row["sample_id"] for row in predictions],
                "artifact_sha256": {
                    name: hashlib.sha256((bundle / name).read_bytes()).hexdigest()
                    for name in ("annotations.json", "predictions.json")
                },
            },
        )
        with (out / "batch_timings.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=["sample_count", "forward_ms"])
            writer.writeheader()
            writer.writerows(timings)
        forward_ms = sum(row["forward_ms"] for row in timings)
        write_json(
            out / "inference_summary.json",
            {
                "model_id": model_id,
                "sample_count": len(predictions),
                "device": str(device),
                "device_name": api.get_device_name(device),
                "precision": "float32",
                "amp": False,
                "tf32_hf32": False,
                "batch_size": args.batch_size,
                "num_workers": args.num_workers,
                "warmup_steps": args.warmup_steps,
                "pin_memory": False,
                "forward_seconds": forward_ms / 1000,
                "forward_ms_per_image": forward_ms / len(predictions),
                "end_to_end_seconds": wall_seconds,
                "timing_scope": "Device events around model forward only; excludes warmup, transfer, sigmoid and scoring",
                "end_to_end_scope": "Data iteration, preprocessing, transfer, forward and collecting predictions; excludes loading, warmup and serialization",
                "peak_memory_allocated_bytes": api.max_memory_allocated(device),
            },
        )
        packages = [
            "torch",
            "torchvision",
            "transformers",
            "safetensors",
            "numpy",
            "Pillow",
            "scikit-learn",
        ]
        if device.type == "npu":
            packages.append("torch-npu")
        write_json(
            out / "model_environment.json",
            {
                "python": platform.python_version(),
                "packages": {
                    name: importlib.metadata.version(name) for name in packages
                },
            },
        )
        write_json(
            out / "inference_output.json",
            {
                "state": "completed",
                "task": "classification",
                "bundles": ["scoring_bundle"],
            },
        )
    except Exception as error:
        write_json(
            out / "inference_output.json",
            {
                "state": "failed",
                "task": "classification",
                "error": str(error),
            },
        )
        raise
    print(f"Inference complete: {out}; run the documented offline scorer separately")
