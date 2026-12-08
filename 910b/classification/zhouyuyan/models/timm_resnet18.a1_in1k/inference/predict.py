#!/usr/bin/env python3
"""Native timm ResNet18-A1 FP32 inference, adapted to the task evaluator bundle."""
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
import timm
from safetensors import safe_open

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


def enumerate_samples(dataset, limit):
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
    # Native ImageNet classifiers use sorted ImageFolder WNID indices.
    categories = [dict(id=i, name=names[synset], synset=synset)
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
            inputs = torch.stack([self.processor(image) for image in images])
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
    for name in ("config.json", "model.safetensors"):
        if source["artifact_sha256"][name] != sha256(weights / name):
            raise ValueError("Weight checksum mismatch: " + name)
    kind, _, index = args.device.partition(":")
    if kind != "npu" or not (index or "0").isdigit():
        raise ValueError("Expected --device npu:N")
    index = int(index or "0")
    configure_backend();torch.npu.set_device(index)
    torch.manual_seed(0)
    device = torch.device("npu", index)
    if timm.__version__ != runtime["timm_version"]:
        raise RuntimeError("Unexpected timm version; revalidate before running")
    native_config = read(weights / "config.json")
    if native_config != runtime["native_model_config"]:
        raise RuntimeError("Native EVA configuration differs from pinned reference")
    print("Loading local pinned ResNet18-A1 checkpoint with native timm...", flush=True)
    model = timm.create_model("local-dir:" + str(weights), pretrained=True, pretrained_strict=True).float().eval()
    with safe_open(str(weights / "model.safetensors"), framework="pt", device="cpu") as checkpoint:
        checkpoint_keys = set(checkpoint.keys())
        if checkpoint.get_slice("fc.weight").get_shape() != [1000, 512] or checkpoint.get_slice("fc.bias").get_shape() != [1000]:
            raise RuntimeError("Expected the original 1000-class ResNet18-A1 checkpoint head")
    missing = set(dict(model.named_parameters())) - checkpoint_keys
    if missing:
        raise RuntimeError("Trained parameter keys missing from the checkpoint: " + str(sorted(missing)))
    data_config = timm.data.resolve_model_data_config(model, use_test_size=True)
    if tuple(data_config["input_size"]) != (3, 288, 288):
        raise RuntimeError("ResNet18-A1 must retain native 288x288 input resolution")
    expected_data = dict(native_config["pretrained_cfg"])
    expected_data["crop_pct"] = expected_data["test_crop_pct"]
    for key in ("crop_mode", "crop_pct", "interpolation"):
        if data_config[key] != expected_data[key]:
            raise RuntimeError("Native EVA data configuration mismatch: " + key)
    processor = timm.data.create_transform(**data_config, is_training=False)
    model = model.to(device)
    if next(model.parameters()).device.type != "npu" or model.num_classes != 1000:
        raise RuntimeError("Expected the native 1000-class ResNet18-A1 model on NPU")
    rows, categories = enumerate_samples(args.dataset, args.limit)
    loader = DataLoader(ImageNetValidation(rows), batch_size=args.batch_size,
                        num_workers=args.workers, shuffle=False, drop_last=False,
                        collate_fn=PreprocessBatch(processor), pin_memory=False)
    predictions, annotations = [], []
    forward_seconds = warmup_seconds = 0.0
    started = perf_counter()
    print(f"NPU: {torch.npu.get_device_name(device.index)}; FP32; selected images: {len(rows)}", flush=True)
    with torch.inference_mode():
        for batch_index, (inputs, sample_ids, labels) in enumerate(loader):
            if inputs.dtype != torch.float32 or tuple(inputs.shape[1:]) != (3, 288, 288):
                raise RuntimeError("Expected native FP32 3x288x288 input")
            inputs = inputs.to(device)
            if batch_index == 0:
                t = perf_counter()
                for _ in range(args.warmup):
                    model(inputs)
                torch.npu.synchronize()
                warmup_seconds = perf_counter() - t
            torch.npu.synchronize()
            t = perf_counter()
            logits = model(inputs)
            torch.npu.synchronize()
            forward_seconds += perf_counter() - t
            if tuple(logits.shape) != (len(sample_ids), 1000):
                raise RuntimeError("Unexpected native ResNet18-A1 classifier output shape")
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
                    native_execution=[dict(device=str(device), dtype="float32", architecture=native_config["architecture"], timm_version=timm.__version__, input_size=data_config["input_size"],
                                           torch=torch.__version__, npu_runtime=torch_npu.__version__,
                                           batch_size=args.batch_size, workers=args.workers,
                                           images=len(rows), forward_seconds=forward_seconds,
                                           timed_batches=len(loader), warmup_iterations=args.warmup,
                                           backend_settings=execution_info(),
                                           end_to_end_seconds_excluding_warmup=elapsed,
                                           forward_images_per_second=len(rows) / forward_seconds,
                                           end_to_end_images_per_second=len(rows) / elapsed)],
                    preprocessing=data_config, preprocessing_selection="native test_input_size/test_crop_pct",
                    checkpoint_loading=dict(native_timm_loader=True, strict=True, original_classifier_shape=[1000,512], all_trainable_parameter_keys_present=True, checkpoint_keys=len(checkpoint_keys)),
                    limitations=["Smoke-subset scores are not full-validation accuracy.",
                                 "FP32 baseline; throughput is not a tuned performance claim.",
                                 "End-to-end time excludes loading, warmup, bundle writing and scoring."])
    publish(args.output, dict(categories=categories, samples=annotations), predictions, metadata)
    print("Result bundle:", args.output, flush=True)


if __name__ == "__main__":
    main()
