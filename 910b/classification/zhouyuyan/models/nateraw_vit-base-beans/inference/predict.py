#!/usr/bin/env python3
"""Native Transformers Beans ViT FP32 inference, adapted to the task evaluator bundle."""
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
from transformers import ViTForImageClassification, AutoImageProcessor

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
    runtime = read(MODEL / "inference/model_config.json")
    source = read(dataset / "meta/source.json")
    wanted = runtime["dataset_source"]
    if any(source.get(k) != wanted[k] for k in ("repo_id", "revision", "split")):
        raise ValueError("Dataset provenance differs from the pinned official Beans test split")
    if source.get("archive_sha256") != wanted["archive"]["lfs"]["sha256"]:
        raise ValueError("Beans test archive identity mismatch")
    mapping = {name: int(idx) for idx, name in config.id2label.items()}
    if mapping != {"angular_leaf_spot": 0, "bean_rust": 1, "healthy": 2}:
        raise ValueError("Native three-class Beans label mapping mismatch")
    directories = {p.name for p in (dataset / "test").iterdir() if p.is_dir()}
    if directories != set(mapping):
        raise ValueError("Test folders do not match all native model labels")
    files = sorted(p for p in (dataset / "test").glob("*/*") if p.is_file())
    hashes = {p.relative_to(dataset).as_posix(): sha256(p) for p in files}
    if len(files) != 128 or hashes != source.get("image_sha256"):
        raise ValueError("Expected all 128 verified original test images, with no changes")
    if limit > len(files):
        raise ValueError("limit exceeds the official test size")
    if limit:
        files = files[:limit]
    return ([(p, p.relative_to(dataset).as_posix(), mapping[p.parent.name]) for p in files],
            [dict(id=i, name=config.id2label[i]) for i in range(3)])


class BeansTest(Dataset):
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
    model, loading = ViTForImageClassification.from_pretrained(
        weights, local_files_only=True, use_safetensors=False, output_loading_info=True, attn_implementation="eager"
    )
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError("Incomplete native checkpoint load: " + str(loading))
    model = model.float().eval().to(device)
    if next(model.parameters()).device.type != "npu":
        raise RuntimeError("Model parameters were not placed on NPU")
    if model.config.num_labels != 3:
        raise ValueError("Expected the native three-class Beans checkpoint")
    rows, categories = enumerate_samples(args.dataset, model.config, args.limit)
    loader = DataLoader(BeansTest(rows), batch_size=args.batch_size,
                        num_workers=args.workers, shuffle=False, drop_last=False,
                        collate_fn=PreprocessBatch(processor), pin_memory=False)
    predictions, annotations = [], []
    forward_seconds = warmup_seconds = 0.0
    started = perf_counter()
    print(f"NPU: {torch.npu.get_device_name(device.index)}; FP32; selected images: {len(rows)}", flush=True)
    with torch.inference_mode():
        for batch_index, (inputs, sample_ids, labels) in enumerate(loader):
            if inputs.dtype != torch.float32 or tuple(inputs.shape[1:]) != (3, 224, 224):
                raise RuntimeError("Expected native FP32 3x224x224 processor output")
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
            if logits.shape != (len(sample_ids), 3) or not torch.isfinite(logits).all().item():
                raise RuntimeError("Expected finite native three-class logits")
            scores, indices = torch.softmax(logits.float(), dim=-1).topk(3, dim=-1)
            scores, indices = scores.cpu().tolist(), indices.cpu().tolist()
            for sid, label, ranked, values in zip(sample_ids, labels, indices, scores):
                annotations.append(dict(sample_id=sid, label=int(label)))
                predictions.append(dict(sample_id=sid, prediction=ranked[0], topk=ranked, scores=values))
            if batch_index % 20 == 0 or len(predictions) == len(rows):
                print(f"{len(predictions)}/{len(rows)} images", flush=True)
    enumerate_samples(args.dataset, model.config, args.limit)
    elapsed = perf_counter() - started - warmup_seconds
    metadata = dict(model=runtime["model_id"], dataset="Beans/test",
                    qualification="smoke_subset" if args.limit else "full_test",
                    revision=source["revision"], weight_sha256=source["artifact_sha256"],
                    native_execution=[dict(device=str(device), dtype="float32", architecture="ViTForImageClassification",
                                           torch=torch.__version__, torch_npu=torch_npu.__version__,
                                           batch_size=args.batch_size, workers=args.workers,
                                           images=len(rows), forward_seconds=forward_seconds,
                                           timed_batches=len(loader), warmup_iterations=args.warmup,
                                           backend_settings=execution_info(),
                                           end_to_end_seconds_excluding_warmup=elapsed,
                                           forward_images_per_second=len(rows) / forward_seconds,
                                           end_to_end_images_per_second=len(rows) / elapsed)],
                    dataset_source=runtime["dataset_source"],
                    dataset_manifest_sha256=sha256(args.dataset / "meta/source.json"),
                    preprocessing=processor.to_dict(), checkpoint_loading=loading,
                    attention_implementation=model.config._attn_implementation,
                    actual_input_size=[3, 224, 224],
                    limitations=["Smoke-subset scores are not full-test accuracy.",
                                 "FP32 baseline; throughput is not a tuned performance claim.",
                                 "End-to-end time excludes loading, warmup, bundle writing and scoring."])
    publish(args.output, dict(categories=categories, samples=annotations), predictions, metadata)
    print("Result bundle:", args.output, flush=True)


if __name__ == "__main__":
    main()
