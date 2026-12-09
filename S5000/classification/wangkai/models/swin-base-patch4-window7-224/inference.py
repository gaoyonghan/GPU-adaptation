import argparse
import csv
import json
import os
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch_musa
from PIL import Image
from transformers import SwinForImageClassification


def preprocess(path, mean, std):
    with Image.open(path) as original:
        image = original.convert("RGB")
        width, height = image.size
        short = min(width, height)
        image = image.resize(
            (width * 256 // short, height * 256 // short), Image.Resampling.BICUBIC
        )
        left = round((image.width - 224) / 2)
        top = round((image.height - 224) / 2)
        cropped = image.crop((left, top, left + 224, top + 224))
        pixels = np.asarray(cropped, dtype=np.float32).transpose(2, 0, 1)
    return torch.from_numpy((pixels / 255.0 - mean) / std)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Swin-Base on ImageNet-1K validation JPEGs.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive integers")

    images = args.input.resolve(strict=True)
    label_path = images.parent / "hf_labels.csv"
    with label_path.open(encoding="utf-8", newline="") as handle:
        samples = [(row["file_name"], int(row["class_id"])) for row in csv.DictReader(handle)]
    samples = samples[:args.limit]
    if not samples:
        raise SystemExit(f"No labeled images found in {label_path}")

    if torch.musa.device_count() != 1:
        raise SystemExit("Expected one visible MUSA GPU. Set MUSA_VISIBLE_DEVICES=1.")
    device = torch.device(args.device)
    model_dir = Path(__file__).resolve().parent
    weights = model_dir / "weights"
    config = json.loads((weights / "preprocessor_config.json").read_text(encoding="utf-8"))
    mean = np.asarray(config["image_mean"], dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(config["image_std"], dtype=np.float32).reshape(3, 1, 1)
    model = SwinForImageClassification.from_pretrained(
        weights, local_files_only=True, use_safetensors=True, attn_implementation="eager"
    ).float().to(device).eval()

    result_root = model_dir / "result"
    result_root.mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="imagenet_val_", dir=result_root))
    device_name = torch.musa.get_device_name(0)
    print(f"Device: {device} ({device_name})", flush=True)
    print(f"Results: {run_dir}", flush=True)

    correct1 = correct5 = 0
    partial = run_dir / "predictions.jsonl.partial"
    started = perf_counter()
    with torch.inference_mode(), partial.open("w", encoding="utf-8") as output:
        for offset in range(0, len(samples), args.batch_size):
            batch = samples[offset:offset + args.batch_size]
            pixels = torch.stack([preprocess(images / name, mean, std) for name, _ in batch])
            logits = model(pixel_values=pixels.to(device)).logits.cpu()
            if not torch.isfinite(logits).all().item():
                raise RuntimeError(f"Non-finite logits at image {offset + 1}")

            scores, indices = logits.softmax(dim=1).topk(5, dim=1)
            for (name, target), ids, values in zip(batch, indices.tolist(), scores.tolist()):
                correct1 += ids[0] == target
                correct5 += target in ids
                prediction = {
                    "image": name,
                    "ground_truth_id": target,
                    "top5": [
                        {"id": idx, "label": model.config.id2label[idx], "score": score}
                        for idx, score in zip(ids, values)
                    ],
                }
                output.write(json.dumps(prediction, ensure_ascii=False) + "\n")

            if offset % (50 * args.batch_size) == 0:
                print(f"Processed {offset + len(batch)}/{len(samples)} images", flush=True)

    elapsed = perf_counter() - started
    partial.rename(run_dir / "predictions.jsonl")
    summary = {
        "model": model_dir.name,
        "device": str(device),
        "device_name": device_name,
        "musa_visible_devices": os.environ.get("MUSA_VISIBLE_DEVICES"),
        "precision": "float32",
        "batch_size": args.batch_size,
        "images": len(samples),
        "top1_accuracy_pct": 100 * correct1 / len(samples),
        "top5_accuracy_pct": 100 * correct5 / len(samples),
        "elapsed_seconds": elapsed,
        "images_per_second": len(samples) / elapsed,
    }
    report = json.dumps(summary, indent=2)
    (run_dir / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
