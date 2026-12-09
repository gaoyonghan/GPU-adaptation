import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

from PIL import Image
import torch
from torch.utils.data import Dataset


class ImageNetValidation(Dataset):
    def __init__(self, image_dir, processor, limit):
        self.image_dir = image_dir.resolve(strict=True)
        self.processor = processor
        self.synsets = (self.image_dir.parent / "imagenet1k_synsets.txt").read_text(
            encoding="utf-8"
        ).splitlines()
        if len(self.synsets) != 1000 or len(set(self.synsets)) != 1000:
            raise ValueError("Expected the canonical 1,000 ImageNet synset IDs.")

        manifest = self.image_dir.parent / "hf_labels.csv"
        self.manifest_sha256 = hashlib.sha256(manifest.read_bytes()).hexdigest()
        self.synsets_sha256 = hashlib.sha256((self.image_dir.parent / "imagenet1k_synsets.txt").read_bytes()).hexdigest()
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

    def verify_sources_unchanged(self):
        if hashlib.sha256((self.image_dir.parent / "hf_labels.csv").read_bytes()).hexdigest() != self.manifest_sha256:
            raise RuntimeError("ImageNet annotation manifest changed during inference")
        if hashlib.sha256((self.image_dir.parent / "imagenet1k_synsets.txt").read_bytes()).hexdigest() != self.synsets_sha256:
            raise RuntimeError("ImageNet class order changed during inference")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        name, target = self.samples[index]
        with Image.open(self.image_dir / name) as original:
            pixels = self.processor(images=original.convert("RGB"), return_tensors="pt")["pixel_values"][0]
        return pixels, target, name



@torch.inference_mode()
def evaluate(model, loader, device, dtype, warmup, output, synsets, progress):
    samples = len(loader.dataset)
    processed = correct1 = correct5 = 0
    forward_seconds = 0.0
    next_report = 1000
    started = perf_counter()
    for batch_index, (pixels, targets, names) in enumerate(loader):
        pixels = pixels.to(device=device, dtype=dtype)
        if batch_index == 0:
            for _ in range(warmup):
                model(pixel_values=pixels).logits

        torch.musa.synchronize(device)
        forward_start = perf_counter()
        logits = model(pixel_values=pixels).logits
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
                    {"id": idx, "label": model.config.id2label[idx], "synset": synsets[idx], "score": score}
                    for idx, score in zip(ids, values)
                ],
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
        processed += len(names)
        if processed >= next_report or processed == samples:
            elapsed = perf_counter() - started
            print(f"Processed {processed:,}/{samples:,} images ({processed / elapsed:.1f} img/s).", flush=True)
            output.flush()
            progress(processed)
            next_report = (processed // 1000 + 1) * 1000

    if processed != samples:
        raise RuntimeError(f"Evaluated {processed} / {samples} validation images.")
    loader.dataset.verify_sources_unchanged()
    return {
        "images": processed,
        "top1_correct": correct1,
        "top5_correct": correct5,
        "forward_seconds": forward_seconds,
        "elapsed_seconds": perf_counter() - started,
    }

