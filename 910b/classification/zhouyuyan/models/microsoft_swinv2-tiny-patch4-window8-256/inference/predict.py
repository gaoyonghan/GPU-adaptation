#!/usr/bin/env python3
"""Native Transformers SwinV2-Tiny FP32 inference, adapted to the task evaluator bundle."""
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
from transformers import Swinv2ForImageClassification, AutoImageProcessor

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
    mapping = read(dataset / "meta/class_to_idx.json")
    if len(mapping) != 1000 or set(mapping.values()) != set(range(1000)):
        raise ValueError("ImageNet class_to_idx.json must define exactly IDs 0..999")
    synsets = sorted(mapping)
    if any(mapping[synset] != i for i, synset in enumerate(synsets)):
        raise ValueError("Class indices do not match the standard ImageNet WNID order")
    names = {}
    for line in (dataset / "meta/LOC_synset_mapping.txt").read_text().splitlines():
        synset, name = line.split(maxsplit=1)
        names[synset] = name
    # Check every model output label against the dataset metadata, not folder enumeration alone.
    for synset, idx in mapping.items():
        model_name = config.id2label[idx].split(",")[0].strip().casefold()
        data_name = names[synset].split(",")[0].strip().casefold()
        if model_name != data_name:
            raise ValueError(f"Class order/name mismatch at {idx}: {model_name!r} vs {data_name!r}")
    categories = [dict(id=i, name=config.id2label[i], synset=synset)
                  for i, synset in enumerate(synsets)]
    files = [p for p in (dataset / "val").glob("*/*")
             if p.is_file() and p.suffix.lower() in (".jpeg", ".jpg", ".png")]
    # Image number order avoids making a smoke test consist only of the first class.
    files.sort(key=lambda p: (p.name, p.parent.name))
    if not files:
        raise ValueError("No images found under dataset/val/<synset>/")
    if not limit and len(files) != 50000:
        raise ValueError(f"Expected 50000 full-validation images, found {len(files)}")
    if limit > len(files):
        raise ValueError("--limit exceeds the available image count")
    if limit:
        files = files[:limit]
    rows = []
    for path in files:
        if path.parent.name not in mapping:
            raise ValueError(f"Unknown validation synset: {path.parent.name}")
        rows.append((path, path.relative_to(dataset).as_posix(), mapping[path.parent.name]))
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
    for name in ("config.json", "preprocessor_config.json", "pytorch_model.bin"):
        if source["artifact_sha256"][name] != sha256(weights / name):
            raise ValueError("Weight checksum mismatch: " + name)
    kind, _, index = args.device.partition(":")
    if kind != "npu" or not (index or "0").isdigit():
        raise ValueError("Expected --device npu:N")
    index = int(index or "0")
    configure_backend();torch.npu.set_device(index)
    torch.manual_seed(0)
    device = torch.device("npu", index)
    processor = AutoImageProcessor.from_pretrained(weights, local_files_only=True, use_fast=False)
    model, loading = Swinv2ForImageClassification.from_pretrained(
        weights, local_files_only=True, use_safetensors=False, output_loading_info=True, attn_implementation="eager"
    )
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError("Incomplete native checkpoint load: " + str(loading))
    model = model.float().eval().to(device)
    if next(model.parameters()).device.type != "npu":
        raise RuntimeError("Model parameters were not placed on NPU")
    if model.config.num_labels != 1000:
        raise ValueError("Expected an ImageNet-1K checkpoint")
    if processor.__class__.__name__ != "ViTImageProcessor":
        raise RuntimeError("Expected the pinned native ViTImageProcessor for SwinV2-Tiny")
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
            if inputs.dtype != torch.float32 or tuple(inputs.shape[1:]) != (3, 256, 256):
                raise RuntimeError("Expected native FP32 3x256x256 processor output")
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
            if tuple(logits.shape) != (len(sample_ids), 1000):
                raise RuntimeError("Unexpected SwinV2-Tiny classifier output shape")
            scores, indices = torch.softmax(logits.float(), dim=-1).topk(5, dim=-1)
            scores, indices = scores.cpu().tolist(), indices.cpu().tolist()
            for sid, label, ranked, values in zip(sample_ids, labels, indices, scores):
                annotations.append(dict(sample_id=sid, label=int(label)))
                predictions.append(dict(sample_id=sid, prediction=ranked[0], topk=ranked, scores=values))
            if batch_index % 20 == 0 or len(predictions) == len(rows):
                print(f"{len(predictions)}/{len(rows)} images", flush=True)
    elapsed = perf_counter() - started - warmup_seconds
    metadata = dict(model=runtime["model_id"], dataset="ImageNet2012/val",
                    qualification="smoke_subset" if args.limit else "full_validation",
                    revision=source["revision"], weight_sha256=source["artifact_sha256"],
                    native_execution=[dict(device=str(device), dtype="float32", architecture="Swinv2ForImageClassification",
                                           torch=torch.__version__, npu_runtime=torch_npu.__version__,
                                           batch_size=args.batch_size, workers=args.workers,
                                           images=len(rows), forward_seconds=forward_seconds,
                                           timed_batches=len(loader), warmup_iterations=args.warmup,
                                           backend_settings=execution_info(),
                                           end_to_end_seconds_excluding_warmup=elapsed,
                                           forward_images_per_second=len(rows) / forward_seconds,
                                           end_to_end_images_per_second=len(rows) / elapsed)],
                    preprocessing=processor.to_dict(), checkpoint_loading=loading,
                    attention_implementation=model.config._attn_implementation,
                    actual_input_size=[3, 256, 256],
                    limitations=["Smoke-subset scores are not full-validation accuracy.",
                                 "FP32 baseline; throughput is not a tuned performance claim.",
                                 "End-to-end time excludes loading, warmup, bundle writing and scoring."])
    publish(args.output, dict(categories=categories, samples=annotations), predictions, metadata)
    print("Result bundle:", args.output, flush=True)


if __name__ == "__main__":
    main()
