#!/usr/bin/env python3
import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parents[3]
CHECKPOINT_REVISION = "f7816c0bbeef13d45d65b58a55d089cc013ceb73"
AIM_SOURCE_REVISION = "a018ae3208ef3289cae9aa024947e0bb3b71d3ff"
DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float16": torch.float16}

sys.path.insert(0, str(MODEL_DIR / "inference"))
from aim.v1.torch.data import val_transforms
from aim.v1.torch.models import AIMForImageClassification


class ImageNetValidation(Dataset):
    def __init__(self, image_dir, image_size, limit):
        self.image_dir = image_dir.resolve(strict=True)
        self.transform = val_transforms(img_size=image_size)
        self.synsets = (self.image_dir.parent / "imagenet1k_synsets.txt").read_text(
            encoding="utf-8"
        ).splitlines()
        if len(self.synsets) != 1000 or len(set(self.synsets)) != 1000:
            raise ValueError("Expected the canonical 1,000 ImageNet synset IDs.")

        manifest = self.image_dir.parent / "hf_labels.csv"
        samples = []
        files = set()
        with manifest.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                name = row["file_name"]
                target = int(row["class_id"])
                if (
                    Path(name).name != name
                    or name in files
                    or not 0 <= target < len(self.synsets)
                    or row["wnid"] != self.synsets[target]
                ):
                    raise ValueError(f"Invalid ImageNet manifest row for {name!r}")
                samples.append((name, target))
                files.add(name)
        if not samples:
            raise ValueError(f"No labeled images in {manifest}")
        self.manifest_count = len(samples)
        self.samples = samples[:limit]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        name, target = self.samples[index]
        with Image.open(self.image_dir / name) as original:
            pixels = self.transform(original.convert("RGB"))
        return pixels, target, name


def build_model(config, state):
    with torch.device("meta"):
        model = AIMForImageClassification(config)
        # The released Hugging Face checkpoint includes the classifier's trained bias.
        linear = model.head.linear
        model.head.linear = torch.nn.Linear(linear.in_features, linear.out_features, bias=True)
    model.load_state_dict(state, strict=True, assign=True)
    return model


def load_model(config, weights, device, dtype):
    start = perf_counter()
    print(f"Loading {weights}", flush=True)
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    model = build_model(config, state)
    del state
    model.eval().to(device=device, dtype=dtype)
    torch.musa.synchronize(device)
    print(f"Checkpoint loaded in {perf_counter() - start:.2f}s.", flush=True)
    return model


@torch.inference_mode()
def evaluate(model, loader, device, dtype, warmup, output, synsets):
    samples = len(loader.dataset)
    processed = correct1 = correct5 = 0
    forward_seconds = 0.0
    next_report = 1000
    started = perf_counter()
    for batch_index, (pixels, targets, names) in enumerate(loader):
        pixels = pixels.to(device=device, dtype=dtype)
        if batch_index == 0:
            for _ in range(warmup):
                model(pixels, max_block_id=None)

        torch.musa.synchronize(device)
        forward_start = perf_counter()
        logits = model(pixels, max_block_id=None)
        torch.musa.synchronize(device)
        forward_seconds += perf_counter() - forward_start

        logits = logits.float().cpu()
        if logits.shape != (len(names), len(synsets)) or not logits.isfinite().all().item():
            raise RuntimeError(f"Unexpected or non-finite logits after {processed} images.")
        scores, indices = logits.softmax(dim=1).topk(5, dim=1)
        for name, target, ids, values in zip(names, targets.tolist(), indices.tolist(), scores.tolist()):
            correct1 += ids[0] == target
            correct5 += target in ids
            row = {
                "image": name,
                "ground_truth_id": target,
                "top5": [
                    {"id": idx, "label": synsets[idx], "score": score}
                    for idx, score in zip(ids, values)
                ],
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
        processed += len(names)
        if processed >= next_report or processed == samples:
            elapsed = perf_counter() - started
            print(f"Processed {processed:,}/{samples:,} images ({processed / elapsed:.1f} img/s).", flush=True)
            output.flush()
            next_report = (processed // 1000 + 1) * 1000

    if processed != samples:
        raise RuntimeError(f"Evaluated {processed} / {samples} validation images.")
    return correct1, correct5, forward_seconds, perf_counter() - started


def main():
    parser = argparse.ArgumentParser(description="Run Apple AIM-7B on the ImageNet-1K validation set.")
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
    if args.batch_size <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("--batch-size and --limit must be positive integers.")
    if args.num_workers < 0 or args.warmup_batches < 0:
        parser.error("--num-workers and --warmup-batches must be nonnegative.")

    import torch_musa  # Registers the MUSA device.

    device = torch.device(args.device)
    if device.type != "musa" or not torch.musa.is_available():
        parser.error("A visible MUSA device is required. Set --device to musa:0 for a single selected card.")
    dtype = DTYPES[args.precision]
    weights_dir = MODEL_DIR / "weights"
    config = json.loads((weights_dir / "config.json").read_text(encoding="utf-8"))
    dataset = ImageNetValidation(args.input, config["img_size"], args.limit)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        multiprocessing_context="spawn" if args.num_workers else None,
    )

    device_name = torch.musa.get_device_name(device)
    print(f"Using {device_name} ({device}, {args.precision}); evaluation images: {len(dataset):,}.", flush=True)
    model = load_model(config, weights_dir / "pytorch_model.bin", device, dtype)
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
        "model": "apple/AIM-7B",
        "checkpoint_revision": CHECKPOINT_REVISION,
        "source_revision": AIM_SOURCE_REVISION,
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
        "probe_layers": config["probe_layers"],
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
