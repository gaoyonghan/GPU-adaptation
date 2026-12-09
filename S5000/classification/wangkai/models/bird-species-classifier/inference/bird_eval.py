import csv
from collections import Counter
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
from time import perf_counter

from PIL import Image
import torch
from torch.utils.data import Dataset


DATASET_REVISION = "c0144eee206ba31f965df45948898c9afba85933"
MANIFEST_HASHES = {
    "test": "4411bf6639142da5c5f31de55f7487ff66cf7b7156963d9e987abb9927856021",
    "validation": "90043c85c9f252f692bef246f0fc85558fff3e175eb01892b720105306a4c1cb",
}


class BirdDataset(Dataset):
    def __init__(self, root, split, processor, id2label, limit):
        self.root = root.expanduser().resolve(strict=True)
        self.split = split
        self.revision = DATASET_REVISION
        self.processor = processor
        self.image_dir = self.root / ("valid" if split == "validation" else "test")
        self.label_path = self.root / f"{split}_labels.csv"
        self.manifest_sha256 = hashlib.sha256(self.label_path.read_bytes()).hexdigest()
        if self.manifest_sha256 != MANIFEST_HASHES[split]:
            raise ValueError(f"Prepared {split} manifest differs from the verified dataset.")
        expected = {int(idx): name for idx, name in id2label.items()}
        labels = {int(idx): name for idx, name in
                  json.loads((self.root / "labels.json").read_text(encoding="utf-8")).items()}
        if labels != expected or set(labels) != set(range(525)):
            raise ValueError("Dataset label order must match all 525 native model classes.")
        source = json.loads((self.root / "source_manifest.json").read_text(encoding="utf-8"))
        if source["repo_id"] != "chriamue/bird-species-dataset" or source["revision"] != DATASET_REVISION:
            raise ValueError("Unexpected dataset source or revision.")
        report = json.loads((self.root / "preparation_report.json").read_text(encoding="utf-8"))
        if report["state"] != "verified_ready" or report["class_count"] != 525:
            raise ValueError("Dataset preparation must finish before inference.")

        samples = []
        self.image_hashes = {}
        counts = Counter()
        with self.label_path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                name = row["file_name"]
                relative = PurePosixPath(name)
                target = int(row["class_id"])
                if (relative.is_absolute() or ".." in relative.parts
                        or len(relative.parts) != 3 or relative.parts[0] != self.image_dir.name
                        or "\\" in name or name in self.image_hashes
                        or target not in labels or row["label"] != labels[target]
                        or relative.parts[1] != labels[target]
                        or not re.fullmatch(r"[0-9a-f]{64}", row["image_sha256"])):
                    raise ValueError(f"Invalid prepared manifest row for {name!r}.")
                image = (self.root / name).resolve(strict=True)
                if not image.is_relative_to(self.image_dir.resolve()) or not image.is_file():
                    raise ValueError(f"Image is outside the selected dataset split: {name!r}.")
                samples.append((name, target))
                self.image_hashes[name] = row["image_sha256"]
                counts[target] += 1
        self.manifest_count = len(samples)
        if self.manifest_count != 2625 or counts != Counter({idx: 5 for idx in range(525)}):
            raise ValueError("Expected 2,625 held-out images: five for each of 525 classes.")
        if limit is not None and limit > self.manifest_count:
            raise ValueError("--limit exceeds the number of available images.")
        self.samples = samples[:limit]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        name, target = self.samples[index]
        data = (self.root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != self.image_hashes[name]:
            raise ValueError(f"Image checksum differs from the verified original: {name}")
        with Image.open(io.BytesIO(data)) as original:
            pixels = self.processor(images=original.convert("RGB"), return_tensors="pt")["pixel_values"][0]
        if tuple(pixels.shape) != (3, 260, 260) or not pixels.isfinite().all().item():
            raise ValueError(f"Unexpected native preprocessing output for {name}.")
        return pixels, target, name


@torch.inference_mode()
def evaluate(model, loader, device, dtype, warmup, output, progress):
    samples = len(loader.dataset)
    processed = correct1 = correct5 = 0
    forward_seconds = 0.0
    next_report = 256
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
        if logits.shape != (len(names), 525) or not logits.isfinite().all().item():
            raise RuntimeError(f"Expected finite (batch, 525) native logits after {processed} images.")
        scores, indices = logits.softmax(dim=1).topk(5, dim=1)
        for name, target, ids, values in zip(names, targets.tolist(), indices.tolist(), scores.tolist()):
            correct1 += ids[0] == target
            correct5 += target in ids
            output.write(json.dumps({
                "image": name,
                "ground_truth_id": target,
                "top5": [{"id": idx, "label": model.config.id2label[idx], "score": score}
                         for idx, score in zip(ids, values)],
            }, ensure_ascii=False, allow_nan=False) + "\n")
        processed += len(names)
        if processed >= next_report or processed == samples:
            elapsed = perf_counter() - started
            print(f"Processed {processed:,}/{samples:,} images ({processed / elapsed:.1f} img/s).",
                  flush=True)
            output.flush()
            progress(processed)
            next_report = (processed // 256 + 1) * 256
    if processed != samples:
        raise RuntimeError(f"Evaluated {processed} / {samples} images.")
    return {
        "images": processed,
        "top1_correct": correct1,
        "top5_correct": correct5,
        "forward_seconds": forward_seconds,
        "elapsed_seconds": perf_counter() - started,
    }
