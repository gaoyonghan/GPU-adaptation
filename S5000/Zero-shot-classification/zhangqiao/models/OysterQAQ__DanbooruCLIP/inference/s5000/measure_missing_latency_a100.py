#!/usr/bin/env python3
"""Measure CUDA image-forward latency on five previously run A100 diagnostics."""

import argparse
import fcntl
import json
import math
import traceback
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import run_restored_top1_a100 as restored
import run_two_imagenet_top1_a100 as imagenet_runner

MODELS_DIR = Path(__file__).resolve().parents[3]
MODELS = {
    47: ("zer0int/CLIP-SAE-ViT-L-14", "ObjectNet-MVT 2023", 4_771, 32),
    55: (restored.CASHBOX_MODEL, "cashbox_v6 train", 40_928, 24),
    59: ("zer0int/LongCLIP-SAE-ViT-L-14", "ObjectNet-MVT 2023", 4_771, 32),
    61: ("flaviagiammarino/pubmed-clip-vit-base-patch32",
         "ImageNet-1k validation", 50_000, 64),
    76: ("OysterQAQ/DanbooruCLIP", "ImageNet-1k validation", 50_000, 64),
}
# Cashbox shards used by the previous A100 classification diagnostic.
CASHBOX_FILES = [{'path': 'data/train-00000-of-00007.parquet',
  'size': 561977679,
  'lfs': {'oid': '6f6313a50d5f266669c9163a9f5b77f2596eb7b0d2005e6ae591e75fd8848c34'}},
 {'path': 'data/train-00001-of-00007.parquet',
  'size': 572039546,
  'lfs': {'oid': 'c9fdd422e6969dce668ba0378694a90a2fe6ba5e232b92c09e424665b42bd621'}},
 {'path': 'data/train-00002-of-00007.parquet',
  'size': 470240627,
  'lfs': {'oid': 'daf647cf135d309fb76e9e32f55589c834df7e31516ac6012a3a8ca92b9967fb'}},
 {'path': 'data/train-00003-of-00007.parquet',
  'size': 409053746,
  'lfs': {'oid': '13389478550bb9e61e6d956a076c8d695989a80c676c65f075d7eb4e003cb21c'}},
 {'path': 'data/train-00004-of-00007.parquet',
  'size': 390935072,
  'lfs': {'oid': '225beb4294de4628da3ab5903a475110e6ca1d53b76fcb92bc7cdfa4914c2676'}},
 {'path': 'data/train-00005-of-00007.parquet',
  'size': 591208051,
  'lfs': {'oid': '1d7e98a8b4f9fb9f845d66ff4f65bbb02031bc752fdda48a2e3cefb26871630b'}},
 {'path': 'data/train-00006-of-00007.parquet',
  'size': 80501613,
  'lfs': {'oid': 'cd45d9b3df9d331763db0663431155f0f46412daddd0fb42c1513d1f951132ed'}}]
IMAGE_FORWARD_SCOPE = "CUDA image encoder and projection on device-resident batch inputs"


class ImageForwardTimer:
    def __init__(self, torch):
        self.torch = torch
        self.total_ms = 0.0
        self.samples = 0
        self.batches = 0

    def attach(self, model, method_name):
        forward = getattr(model, method_name)
        start = self.torch.cuda.Event(enable_timing=True)
        end = self.torch.cuda.Event(enable_timing=True)

        def timed_forward(*args, **kwargs):
            pixels = args[0] if args else kwargs["pixel_values"]
            stream = self.torch.cuda.current_stream(pixels.device)
            start.record(stream)
            result = forward(*args, **kwargs)
            end.record(stream)
            end.synchronize()
            self.total_ms += start.elapsed_time(end)
            self.samples += int(pixels.shape[0])
            self.batches += 1
            return result

        setattr(model, method_name, timed_forward)

    def summary(self, expected_count):
        if self.samples != expected_count or not math.isfinite(self.total_ms) or self.total_ms <= 0:
            raise ValueError(f"Incomplete or invalid timing: {self.samples}/{expected_count} images, {self.total_ms} ms")
        return {
            "sample_count": self.samples,
            "timed_batches": self.batches,
            "total_latency_s": self.total_ms / 1_000,
            "avg_latency_ms": self.total_ms / self.samples,
            "image_forward_ms_per_sample": self.total_ms / self.samples,
            "forward_timing_scope": IMAGE_FORWARD_SCOPE,
            "timing_method": "CUDA events on current stream; synchronize end event for every batch",
        }


def prepare_mvt(numbers):
    _, evaluator = restored.load_mvt_evaluators()
    mapping, records, labels, images = evaluator.preflight([MODELS[number][0] for number in numbers])
    for image in images.values():
        restored.scoped(image)
    if len(records) != MODELS[numbers[0]][2]:
        raise ValueError(f"ObjectNet-MVT sample count changed: {len(records)}")
    return evaluator, {entry["model_id"]: entry for entry in mapping["model_to_dataset_to_reference"]}, records, labels, images


def run_mvt(prepared, model, batch_size, timer):
    evaluator, mapping, records, labels, images = prepared
    adapter_class = evaluator.Adapter

    def build_adapter(model_id):
        adapter = adapter_class(model_id)
        timer.attach(adapter.model, "get_image_features")
        return adapter

    with patch.object(evaluator, "Adapter", build_adapter):
        result = evaluator.run_model(model, mapping[model], records, labels, images, batch_size)
    return mapping[model], result["metrics"]["combined"]["unique_image_accuracy_percent"]


def prepare_cashbox(directory):
    preflight = restored.scoped(directory / "cashbox_preflight.json")
    evaluator = restored.load_cashbox_evaluator(
        CASHBOX_FILES, restored.scoped(directory / "metrics.json"), preflight,
    )
    for shard in evaluator.DATASET_ROOT.glob("data/train-*.parquet"):
        restored.scoped(shard)
    mapping, shards = evaluator.preflight()
    return evaluator, mapping["model_to_dataset_to_reference"], shards


def run_cashbox(prepared, model, batch_size, timer):
    evaluator, mapping, shards = prepared
    adapter = evaluator.b01.OpenCLIPAdapter(model)
    timer.attach(adapter.model, "encode_image")
    result = evaluator.evaluate(adapter, shards, batch_size=batch_size)
    return mapping, result["policies"]["primary_explicitness"]["metrics"]["accuracy_percent"]


def prepare_imagenet(numbers):
    import imagenet_native_a100 as imagenet

    dataset, protocol, records, labels, templates = imagenet_runner.preflight(
        imagenet, [MODELS[number][0] for number in numbers],
    )
    if dataset["rows"] != MODELS[numbers[0]][2]:
        raise ValueError(f"ImageNet validation sample count changed: {dataset['rows']}")
    return imagenet, dataset, protocol, {record["model_id"]: record for record in records}, labels, templates


def run_imagenet(prepared, model, batch_size, timer):
    imagenet, dataset, protocol, records, labels, templates = prepared
    result = imagenet_runner.run_model(
        imagenet, dataset, protocol, records[model], labels, templates, batch_size=batch_size, forward_timer=timer,
    )
    return {**records[model], "dataset": dataset, "protocol": protocol}, result["top1_percent"]


def model_run_directory(model_id, run_id):
    model_dir = MODELS_DIR / model_id.replace("/", "__")
    if not model_dir.is_dir():
        raise ValueError(f"Missing model directory: {model_dir}")
    return restored.scoped(model_dir / "result" / "latency_backfill" / run_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=int, choices=tuple(MODELS), nargs="+", default=list(MODELS))
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    selected = list(dict.fromkeys(args.models))
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directories = {
        number: model_run_directory(MODELS[number][0], run_id) for number in selected
    }
    for number, directory in directories.items():
        directory.mkdir(parents=True, exist_ok=False)
        print(f"LATENCY_RUN_DIR {number} {directory}", flush=True)

    with ExitStack() as stack:
        for entry in (restored.SETUP / ".recovered_top1.lock", restored.SETUP / "tmp/two_imagenet_top1.lock"):
            lock_path = restored.scoped(entry)
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context(lock_path.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        restored.bootstrap()

        groups = (
            ((47, 59), prepare_mvt, run_mvt),
            ((55,), lambda numbers: prepare_cashbox(directories[numbers[0]]), run_cashbox),
            ((61, 76), prepare_imagenet, run_imagenet),
        )
        jobs = {}
        for numbers, prepare, run in groups:
            requested = [number for number in selected if number in numbers]
            if not requested:
                continue
            try:
                prepared = prepare(requested)
                for number in requested:
                    jobs[number] = (run, prepared)
            except Exception:
                print(f"PREFLIGHT_FAILED {requested}", flush=True)
                traceback.print_exc()

        failed = set(selected) - jobs.keys()
        if args.preflight_only:
            return int(bool(failed))
        if not jobs:
            return 1

        import torch

        if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
            raise RuntimeError("A100 CUDA device unavailable")
        torch.set_num_threads(4)
        for number in selected:
            if number not in jobs:
                continue
            model, dataset, count, batch_size = MODELS[number]
            run, prepared = jobs[number]
            timer = ImageForwardTimer(torch)
            try:
                mapping, accuracy = run(prepared, model, batch_size, timer)
                result = {
                    "model_number": number,
                    "model_name": model,
                    "dataset_name": dataset,
                    "batch_size": batch_size,
                    "classification_top1_percent": accuracy,
                    "purpose": "timing on previous classification diagnostic protocol",
                    "strict_official_acceptance": False,
                    "device": torch.cuda.get_device_name(),
                    "pytorch_version": torch.__version__,
                    "evaluation_mapping": mapping,
                    **timer.summary(count),
                }
                restored.write_result(restored.scoped(directories[number] / "metrics.json"), result)
                print(f"LATENCY_RESULT {number} {result['avg_latency_ms']:.6f} ms/image", flush=True)
            except Exception:
                failed.add(number)
                print(f"LATENCY_FAILED {number}", flush=True)
                traceback.print_exc()
            finally:
                torch.cuda.empty_cache()

    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
