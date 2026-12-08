#!/usr/bin/env python3
"""Native Transformers birds EfficientNet-B2 FP32 inference, adapted to the task evaluator bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
import torch_npu

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import EfficientNetForImageClassification, EfficientNetImageProcessor

MODEL = Path(__file__).resolve().parents[1]
TASK = MODEL.parents[2]
sys.path.insert(0, str(TASK))
from output_format import publish
from device_runtime import execution_info, configure_backend


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def enumerate_samples(dataset, config, limit):
    from collections import Counter
    runtime = read(MODEL / "inference/model_config.json")
    source = read(dataset / "meta/source.json")
    if source.get("split") != "test" or source.get("archive_sha256") != runtime["dataset_source"]["archive"]["lfs"]["sha256"]:
        raise ValueError("Dataset does not match the pinned Birds525 test split")
    normalize = lambda name: " ".join(name.split()).casefold()
    mapping = {normalize(name): int(idx) for idx, name in config.id2label.items()}
    if len(mapping) != 525 or set(mapping.values()) != set(range(525)):
        raise ValueError("Expected exactly 525 unambiguous model bird labels")
    directories = [p for p in (dataset / "test").iterdir() if p.is_dir()]
    if len(directories) != 525 or {normalize(p.name) for p in directories} != set(mapping):
        raise ValueError("Test folder classes do not match model labels")
    files = [p for p in (dataset / "test").glob("*/*") if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    files.sort(key=lambda p: (p.name, p.parent.name))
    counts = Counter(normalize(p.parent.name) for p in files)
    if len(files) != 2625 or set(counts.values()) != {5}:
        raise ValueError("Expected all 2625 test images, 5 per bird class")
    if limit > len(files):
        raise ValueError("limit exceeds available test images")
    if limit:
        files = files[:limit]
    rows = [(p, p.relative_to(dataset).as_posix(), mapping[normalize(p.parent.name)]) for p in files]
    categories = [dict(id=i, name=config.id2label[i]) for i in range(525)]
    return rows, categories


class ImageNetValidation(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path, sid, label = self.rows[idx]
        with Image.open(path) as source:
            image = source.convert("RGB")
        return image, sid, label


class PreprocessBatch:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, rows):
        images, sample_ids, labels = zip(*rows)
        try:
            inputs = self.processor(images=list(images), return_tensors="pt")["pixel_values"]
        finally:
            for image in images:
                image.close()
        return inputs, sample_ids, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output bundle already exists")
    if not torch.npu.is_available():
        raise RuntimeError("NPU unavailable; this entry does not fall back to CPU")
    runtime = read(MODEL / "inference/model_config.json")
    weights = MODEL / "weights"
    source = read(weights / "source.json")
    if source["repo_id"] != runtime["model_id"] or source["revision"] != runtime["revision"]:
        raise ValueError("Weight provenance does not match the pinned model")
    for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
        if source["artifact_sha256"][name] != sha256(weights / name):
            raise ValueError("Weight checksum mismatch: " + name)
    kind, _, index = args.device.partition(":")
    if kind != "npu" or not (index or "0").isdigit():
        raise ValueError("Expected --device npu:N")
    index = int(index or "0")
    configure_backend();torch.npu.set_device(index)
    torch.manual_seed(0)
    device = torch.device("npu", index)
    processor = EfficientNetImageProcessor.from_pretrained(weights, local_files_only=True)
    model, loading = EfficientNetForImageClassification.from_pretrained(
        weights, local_files_only=True, use_safetensors=True, output_loading_info=True
    )
    if loading["missing_keys"] or loading["unexpected_keys"] or loading["mismatched_keys"]:
        raise RuntimeError("Incomplete native EfficientNet checkpoint load: " + str(loading))
    model = model.float().eval().to(device)
    if next(model.parameters()).device.type != "npu":
        raise RuntimeError("Model parameters were not placed on NPU")
    if model.config.num_labels != 525:
        raise ValueError("Expected the native 525-class bird checkpoint")
    rows, categories = enumerate_samples(args.dataset, model.config, args.limit)
    loader = DataLoader(ImageNetValidation(rows), batch_size=args.batch_size,
                        num_workers=args.workers, shuffle=False, drop_last=False,
                        collate_fn=PreprocessBatch(processor), pin_memory=False)
    predictions, annotations = [], []
    forward_seconds = warmup_seconds = 0.0
    started = perf_counter()
    print(f"NPU: {torch.npu.get_device_name(device.index)}; FP32; selected images: {len(rows)}", flush=True)
    with torch.inference_mode():
        for batch_index, (inputs, sample_ids, labels) in enumerate(loader):
            inputs = inputs.to(device)
            if batch_index == 0:
                t = perf_counter()
                for _ in range(args.warmup):
                    model(pixel_values=inputs)
                torch.npu.synchronize()
                warmup_seconds = perf_counter() - t
            torch.npu.synchronize()
            t = perf_counter()
            logits = model(pixel_values=inputs).logits
            torch.npu.synchronize()
            forward_seconds += perf_counter() - t
            scores, indices = torch.softmax(logits.float(), dim=-1).topk(5, dim=-1)
            scores, indices = scores.cpu().tolist(), indices.cpu().tolist()
            for sid, label, ranked, values in zip(sample_ids, labels, indices, scores):
                annotations.append(dict(sample_id=sid, label=int(label)))
                predictions.append(dict(sample_id=sid, prediction=ranked[0], topk=ranked, scores=values))
            if batch_index % 20 == 0 or len(predictions) == len(rows):
                print(f"{len(predictions)}/{len(rows)} images", flush=True)
    elapsed = perf_counter() - started - warmup_seconds
    metadata = dict(model=runtime["model_id"], dataset="Birds525/test",
                    qualification="smoke_subset" if args.limit else "full_test",
                    revision=source["revision"], weight_sha256=source["artifact_sha256"],
                    native_execution=[dict(device=str(device), dtype="float32", architecture="EfficientNetForImageClassification",
                                           torch=torch.__version__, npu_runtime=torch_npu.__version__,
                                           batch_size=args.batch_size, workers=args.workers,
                                           images=len(rows), forward_seconds=forward_seconds,
                                           timed_batches=len(loader), warmup_iterations=args.warmup,
                                           backend_settings=execution_info(),
                                           end_to_end_seconds_excluding_warmup=elapsed,
                                           forward_images_per_second=len(rows) / forward_seconds,
                                           end_to_end_images_per_second=len(rows) / elapsed)],
                    preprocessing=processor.to_dict(),
                    checkpoint_loading=loading, dataset_source=runtime["dataset_source"],
                    limitations=["Smoke-subset scores are not full-test accuracy.",
                                 "FP32 baseline; throughput is not a tuned performance claim.",
                                 "End-to-end time excludes loading, warmup, bundle writing and scoring."])
    publish(args.output, dict(categories=categories, samples=annotations), predictions, metadata)
    print("Result bundle:", args.output, flush=True)


if __name__ == "__main__":
    main()
