#!/usr/bin/env python3
"""Run locally supplied Apple MobileViTv2 on Ascend NPU and publish a project classification scoring bundle."""

import argparse
import csv
import functools
import hashlib
import json
import os
import platform
import random
import re
import socket
import sys
import subprocess
import time
import traceback
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

MODEL_ID = "apple/mobilevitv2-1.0-imagenet1k-256"
MODEL_REVISION = None
MODEL_HASHES = {
    "config.json": "025dd04b3d71de340d01f2909731745f1af30023b5220167e2408e2aa8be5620",
    "preprocessor_config.json": "0f1bb7db9c49c956067122e0f0f19e9a07e14b90d33d6b77f91a0d05fefa5bcf",
    "pytorch_model.bin": "895b830a71a8cce260b2f45d2691d1bd075e843b9d5182f778b5c07d23ae2933",
}
MODEL_CONFIG = {
    "model_type": "mobilevitv2",
    "width_multiplier": 1.0,
    "num_channels": 3,
    "patch_size": 2,
    "output_stride": 32,
}
MODEL_ROOT = Path(__file__).resolve().parent
DATASET_DIR = MODEL_ROOT.parents[3] / "dataset" / "imagenet-1k"
SYNSETS_SHA256 = "70002b0ff5de60a3a17a82dbfcff291931f96225ddf941ad2e182fc39e183d15"
EXTENSIONS = {".jpeg", ".jpg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SHANGHAI = timezone(timedelta(hours=8))
for thread_variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[thread_variable] = "1"


def now():
    return datetime.now(SHANGHAI).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_synsets(path):
    if sha256(path) != SYNSETS_SHA256:
        raise ValueError(
            "Synset mapping hash differs from the pinned ImageNet-1k mapping"
        )
    names = Path(path).read_text(encoding="utf-8").splitlines()
    if len(names) != 1000 or len(set(names)) != 1000:
        raise ValueError("Synset mapping must contain exactly 1000 unique entries")
    return names


def image_path(root, name):
    relative = Path(name)
    if relative.is_absolute():
        raise ValueError(f"Image name must be relative to --data-root: {name}")
    resolved = (root / relative).resolve()
    # Keep the CSV sample ID while reading the shared class-directory cache.
    if (
        resolved.is_relative_to(root)
        and not resolved.is_file()
        and len(relative.parts) == 1
    ):
        identity, _, synset = relative.stem.rpartition("_")
        if re.fullmatch(r"ILSVRC2012_val_[0-9]{8}", identity) and re.fullmatch(
            r"n[0-9]{8}", synset
        ):
            resolved = (root / synset / (identity + relative.suffix)).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"Missing image or path outside --data-root: {name}")
    if resolved.suffix.lower() not in EXTENSIONS:
        raise ValueError(f"Unsupported image extension: {name}")
    return resolved


def build_samples(root, synsets, manifest=None):
    """Return (relative image path, global zero-based model class ID)."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")
    by_synset = {name: index for index, name in enumerate(synsets)}
    samples = []
    if manifest is not None:
        with Path(manifest).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = set(reader.fieldnames or [])
            if "file_name" not in fields or not fields.intersection(
                {"wnid", "class_id"}
            ):
                raise ValueError(
                    "Manifest requires file_name and wnid or class_id columns"
                )
            for line, row in enumerate(reader, 2):
                if None in row:
                    raise ValueError(f"Malformed manifest CSV at line {line}")
                name = (row.get("file_name") or "").strip()
                wnid = (row.get("wnid") or "").strip()
                class_id = (row.get("class_id") or "").strip()
                if "wnid" in fields and wnid not in by_synset:
                    raise ValueError(
                        f"Unknown or missing wnid at manifest line {line}: {wnid}"
                    )
                if "class_id" in fields and not re.fullmatch(r"[0-9]+", class_id):
                    raise ValueError(
                        f"Invalid model class_id at manifest line {line}: {class_id}"
                    )
                target = by_synset[wnid] if wnid else int(class_id)
                if not 0 <= target < 1000:
                    raise ValueError(
                        f"Model class_id outside 0..999 at manifest line {line}"
                    )
                if wnid and class_id and target != int(class_id):
                    raise ValueError(
                        f"wnid and class_id disagree at manifest line {line}"
                    )
                samples.append((name, target))
    else:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            relative = path.relative_to(root)
            if len(relative.parts) < 2 or relative.parts[0] not in by_synset:
                raise ValueError(
                    f"Image needs a known wnid directory or a CSV manifest: {relative}"
                )
            samples.append((relative.as_posix(), by_synset[relative.parts[0]]))
    seen = set()
    for name, _ in samples:
        resolved = image_path(root, name)
        if resolved in seen:
            raise ValueError(f"Duplicate image path in dataset: {name}")
        seen.add(resolved)
    if not samples:
        raise ValueError("No labeled images found")
    return samples


def select_samples(samples, expected, limit, seed):
    if len(samples) != expected:
        raise ValueError(
            f"Expected {expected} images, found {len(samples)}; check the dataset/manifest"
        )
    counts = Counter(target for _, target in samples)
    if expected == 50000 and (len(counts) != 1000 or set(counts.values()) != {50}):
        raise ValueError(
            "Full ImageNet-1k validation requires 1000 classes with 50 images each"
        )
    if limit is not None:
        if not 1 <= limit <= len(samples):
            raise ValueError("--limit must be between 1 and the indexed image count")
        indices = sorted(random.Random(seed).sample(range(len(samples)), limit))
        return [samples[index] for index in indices]
    return samples


def top5_predictions(cpu_logits):
    """Rank by descending logits; break exact ties by lower canonical class ID."""
    if cpu_logits.ndim != 2 or cpu_logits.shape[1] < 5:
        raise ValueError("Top-5 requires a batch of logits with at least five classes")
    top_ids = cpu_logits.argsort(dim=-1, descending=True, stable=True)[:, :5]
    top_scores = cpu_logits.softmax(dim=-1).gather(1, top_ids)
    return top_ids.tolist(), top_scores.tolist()


def init_worker_threads(worker_id, *, output_dir):
    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    record = {
        "worker_id": worker_id,
        "pid": os.getpid(),
        "cpu_threads": torch.get_num_threads(),
        "cpu_interop_threads": torch.get_num_interop_threads(),
    }
    if (record["cpu_threads"], record["cpu_interop_threads"]) != (1, 1):
        raise RuntimeError("DataLoader worker thread settings differ from 1/1")
    folder = Path(output_dir) / "worker_threads"
    folder.mkdir(exist_ok=True)
    (folder / f"worker_{worker_id}.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )


class ImageDataset:
    def __init__(self, root, samples):
        self.root = root
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from PIL import Image

        name, _ = self.samples[index]
        try:
            with Image.open(image_path(self.root, name)) as image:
                rgb = image.convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Unable to decode image: {name}") from exc
        return index, rgb


class ImageCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, rows):
        indices, images = zip(*rows)
        pixels = self.processor(images=list(images), return_tensors="pt")[
            "pixel_values"
        ]
        return list(indices), pixels


def npu_index(value):
    match = re.fullmatch(r"npu:([0-9]+)", value)
    if not match:
        raise argparse.ArgumentTypeError("Use npu:N")
    return int(match.group(1))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", "--dataset", type=Path, default=DATASET_DIR / "val"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DATASET_DIR / "hf_labels.csv",
        help="CSV: file_name plus wnid or canonical 0-based class_id",
    )
    parser.add_argument("--model-dir", type=Path, default=MODEL_ROOT / "weights")
    parser.add_argument(
        "--synsets", type=Path, default=DATASET_DIR / "imagenet1k_synsets.txt"
    )
    parser.add_argument("--dataset-name", default="ImageNet-1K validation")
    parser.add_argument("--expected-samples", type=int, default=50000)
    parser.add_argument("--phase", choices=("smoke", "full"))
    parser.add_argument(
        "--limit",
        "--max-images",
        type=int,
        help="Evaluate a seeded random subset, not full validation",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="CPU loader workers; 0 runs in the main process",
    )
    parser.add_argument("--device", type=npu_index, default=0)
    parser.add_argument("--runtime", choices=("native",), default="native")
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Warmup batches, excluded from accuracy and timing",
    )
    parser.add_argument(
        "--progress-every", type=int, default=10, help="Print progress every N batches"
    )
    parser.add_argument(
        "--output-dir",
        "--output-root",
        type=Path,
        help="Must not exist; default: result/run_smoke or result/run_910b_001",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate paths, labels and model hashes without loading torch",
    )
    args = parser.parse_args()
    if args.phase == "full" and args.limit is not None:
        parser.error("--phase full requires the complete dataset")
    if args.phase == "smoke" and args.limit is None:
        args.limit = 10
    if (
        min(args.expected_samples, args.batch_size, args.progress_every) < 1
        or min(args.workers, args.device, args.warmup) < 0
    ):
        parser.error(
            "Counts and batch size must be positive; workers, device and warmup must be nonnegative"
        )
    if (args.expected_samples, args.batch_size, args.workers, args.warmup) != (
        50000,
        32,
        4,
        1,
    ):
        parser.error(
            "Fixed classification settings require expected-samples=50000, batch-size=32, workers=4, warmup=1; use --limit only for a smoke subset"
        )
    return args


def validate_model_config(config, expected):
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(
                f"Model configuration differs: {key}: {config.get(key)} != {value}"
            )


def publish_score_bundle(output, result, samples, labels, publish):
    """Convert completed native predictions using the project's unchanged contract."""
    raw = output / "predictions.csv"
    predictions = []
    with raw.open(encoding="utf-8", newline="") as stream:
        for (sample_id, target), row in zip(
            samples, csv.DictReader(stream), strict=True
        ):
            if row["file_name"] != sample_id or int(row["target_id"]) != target:
                raise ValueError(
                    f"Prediction and selected ImageNet label disagree: {sample_id}"
                )
            ranking = json.loads(row["top5_ids"])
            if len(ranking) != 5:
                raise ValueError(f"Missing native Top-5 ranking: {sample_id}")
            predictions.append(
                dict(
                    sample_id=sample_id,
                    prediction=int(row["predicted_id"]),
                    topk=ranking,
                    scores=json.loads(row["top5_scores"]),
                )
            )
    annotation = {
        "schema": "model-eval/classification-annotations/v1",
        "categories": [{"id": i, "name": labels[i]} for i in sorted(labels)],
        "samples": [{"sample_id": name, "label": target} for name, target in samples],
    }
    dataset = result["dataset"]
    metadata = {
        "model": {
            "model_id": result["model_id"],
            "revision": result["verified_model_revision"],
        },
        "dataset": dict(dataset, id="imagenet-1k", split="validation"),
        "qualification": (
            "ImageNet-1K full validation"
            if dataset["coverage"] == "all_indexed_images"
            else "ImageNet-1K smoke subset"
        ),
        "source": {
            "predictions": {"path": str(raw), "sha256": sha256(raw)},
            "ground_truth": {
                "kind": "independent_imagenet_manifest",
                "path": dataset["manifest"],
                "sha256": dataset["manifest_sha256"],
            },
            "model_file_sha256": result["model_file_sha256"],
            "evaluator_source_sha256": result["script_sha256"],
        },
        "native_execution": [dict(result["execution"], settings=result["settings"])],
        "timing": result["timing"],
        "preprocessing": result["preprocessing"],
        "conversion": {
            "sample_id": "original_relative_image_path",
            "ranking": "native_saved_order",
            "class_mapping": "canonical_imagenet_1k",
            "dropped_samples": 0,
        },
    }
    bundle = output / "standardized_classification"
    publish(bundle, annotation, predictions, metadata)
    result["scoring_bundle"] = str(bundle)


def run_inference(args, result, log, output):
    root = args.data_root.resolve()
    model_dir = args.model_dir.resolve()
    image_size = 256
    synsets = load_synsets(args.synsets)
    checksum_file = model_dir / "model_files.sha256"
    lines = checksum_file.read_text(encoding="utf-8").splitlines()
    expected_hashes = {}
    for line in lines:
        if not line or line.startswith("#"):
            continue
        digest, filename = line.split(maxsplit=1)
        if filename in expected_hashes or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid model checksum manifest")
        expected_hashes[filename] = digest
    if expected_hashes != MODEL_HASHES:
        raise ValueError(
            "Model checksum manifest does not identify the pinned MobileViTv2"
        )
    hashes = {name: sha256(model_dir / name) for name in sorted(MODEL_HASHES)}
    if hashes != expected_hashes:
        raise ValueError("Model file hashes differ from the verified manifest")
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    validate_model_config(config, MODEL_CONFIG)
    labels = {int(index): label for index, label in config["id2label"].items()}
    if set(labels) != set(range(1000)):
        raise ValueError("Model config must define class IDs 0..999")
    indexed = build_samples(root, synsets, args.manifest)
    samples = select_samples(indexed, args.expected_samples, args.limit, args.seed)
    digest = hashlib.sha256()
    for name, target in indexed:
        digest.update(
            json.dumps(
                [name, target, image_path(root, name).stat().st_size],
                ensure_ascii=False,
            ).encode()
            + b"\n"
        )
    result.update(
        {
            "model_id": MODEL_ID,
            "verified_model_revision": MODEL_REVISION,
            "model_dir": str(model_dir),
            "model_file_sha256": hashes,
            "script_sha256": sha256(__file__),
            "synsets_sha256": sha256(args.synsets),
            "dataset": {
                "name": args.dataset_name,
                "root": str(root),
                "layout": "csv_manifest" if args.manifest else "wnid_folders",
                "manifest": str(args.manifest.resolve()) if args.manifest else None,
                "manifest_sha256": sha256(args.manifest) if args.manifest else None,
                "indexed_count": len(indexed),
                "selected_count": len(samples),
                "indexed_class_count": len({target for _, target in indexed}),
                "coverage": "all_indexed_images"
                if len(samples) == len(indexed)
                else "random_subset",
                "subset_seed": args.seed if args.limit is not None else None,
                "index_sha256": digest.hexdigest(),
                "index_hash_scope": "Ordered relative paths, canonical targets and file sizes; not image-content hashes.",
            },
            "preprocessing": {
                "source": "local official preprocessor_config.json",
                "input_shape": [3, image_size, image_size],
                "source_color": "RGB",
                "model_channel_order": "RGB",
                "random_augmentation": False,
            },
        }
    )
    with (output / "samples.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file_name", "wnid", "class_id"])
        writer.writerows((name, synsets[target], target) for name, target in samples)
    log(
        f"Validated {len(indexed)} labeled images; selected {len(samples)}; mapping and model hashes verified."
    )
    if args.validate_only:
        result["status"] = "validated_only_no_inference"
        return

    sys.path.insert(0, str(MODEL_ROOT / "inference"))
    import numpy as np
    import PIL
    import torch
    import torch_npu
    from classification import publish

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    import transformers
    from torch.utils.data import DataLoader
    from transformers import AutoImageProcessor, MobileViTV2ForImageClassification

    if not torch.npu.is_available() or args.device >= torch.npu.device_count():
        raise RuntimeError(f"NPU device {args.device} is unavailable")
    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    processor = AutoImageProcessor.from_pretrained(
        str(model_dir),
        local_files_only=True,
        use_fast=False,
        do_flip_channel_order=False,
    )
    result["preprocessing"]["processor_configuration"] = processor.to_dict()
    result["preprocessing"]["uploaded_processor_configuration"] = json.loads(
        (model_dir / "preprocessor_config.json").read_text(encoding="utf-8")
    )
    result["preprocessing"]["override"] = {
        "do_flip_channel_order": False,
        "reason": "Apple dataset reader uses RGB and ToTensor preserves channels; converter only renames checkpoint keys",
        "reference": "https://github.com/apple/ml-cvnets/blob/main/data/datasets/dataset_base.py",
    }
    model, loading = MobileViTV2ForImageClassification.from_pretrained(
        str(model_dir),
        local_files_only=True,
        use_safetensors=False,
        output_loading_info=True,
    )
    if any(
        loading.get(key)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise RuntimeError(f"Checkpoint did not load exactly: {loading}")
    result["weight_loading"] = loading
    model = model.eval().to(device=device, dtype=torch.float32)
    validate_model_config(model.config.to_dict(), MODEL_CONFIG)
    if model.training or {p.dtype for p in model.parameters()} != {torch.float32}:
        raise RuntimeError("Actual model must use eval mode and FP32 parameters")
    if {parameter.device for parameter in model.parameters()} != {device}:
        raise RuntimeError("Model parameters are not all on the selected NPU device")
    dataset = ImageDataset(root, samples)
    collator = ImageCollator(processor)
    loader_options = {"multiprocessing_context": "spawn"} if args.workers else {}
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collator,
        drop_last=False,
        pin_memory=False,
        worker_init_fn=functools.partial(init_worker_threads, output_dir=str(output)),
        **loader_options,
    )
    result.update(
        {
            "execution": {
                "hostname": socket.gethostname(),
                "pid": os.getpid(),
                "python_executable": sys.executable,
                "backend": "npu",
                "model_parameter_device": str(next(model.parameters()).device),
                "model_parameter_dtype": str(next(model.parameters()).dtype),
            },
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "torch": torch.__version__,
                "torch_npu": torch_npu.__version__,
                "transformers": transformers.__version__,
                "numpy": np.__version__,
                "pillow": PIL.__version__,
            },
            "npu": {
                "name": torch.npu.get_device_name(args.device),
                "device": str(device),
                "visible_count": torch.npu.device_count(),
            },
            "settings": {
                "dtype": "float32",
                "execution_mode": "eager",
                "batch_size": args.batch_size,
                "workers": args.workers,
                "warmup_batches": args.warmup,
                "amp_enabled": False,
                "cpu_threads": torch.get_num_threads(),
                "cpu_interop_threads": torch.get_num_interop_threads(),
            },
            "metrics": {
                "top1": "Highest-scoring class equals the canonical target ID",
                "top5": "Canonical target ID is present among the five highest-scoring classes",
                "ranking": "Descending logits; exact ties choose lower canonical class ID first",
            },
            "prediction_schema_version": 2,
        }
    )
    log(f"Host: {socket.gethostname()}; PID: {os.getpid()}; Python: {sys.executable}")
    log(
        f"NPU: {result['npu']['name']} ({device}); FP32, eager, batch size {args.batch_size}"
    )
    with torch.inference_mode():
        if args.limit is not None:
            names, pixels = collator([dataset[0]])
            logits = model(
                pixel_values=pixels.to(device=device, dtype=torch.float32)
            ).logits
            torch.npu.synchronize(device)
            if (
                logits.shape != (1, 1000)
                or logits.device != device
                or logits.dtype != torch.float32
                or not torch.isfinite(logits).all().item()
            ):
                raise RuntimeError("Single-image probe returned invalid logits")
            result["single_image_check"] = {
                "file_name": samples[names[0]][0],
                "top1_id": int(logits.argmax(dim=-1).item()),
            }
        if args.warmup:
            _, warm_pixels = collator(
                [dataset[i] for i in range(min(args.batch_size, len(dataset)))]
            )
            warm_pixels = warm_pixels.to(device=device, dtype=torch.float32)
            for _ in range(args.warmup):
                model(pixel_values=warm_pixels)
            torch.npu.synchronize(device)
            del warm_pixels
        forward_seconds = 0.0
        batches = 0
        started = time.perf_counter()
        fields = [
            "file_name",
            "target_id",
            "target_wnid",
            "target_label",
            "predicted_id",
            "predicted_wnid",
            "predicted_label",
            "score",
            "correct",
            "top5_ids",
            "top5_wnids",
            "top5_labels",
            "top5_scores",
            "top5_correct",
        ]
        with (output / "predictions.csv").open(
            "x", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            for indices, pixels in loader:
                if tuple(pixels.shape[1:]) != (3, image_size, image_size):
                    raise RuntimeError(f"Unexpected input shape: {tuple(pixels.shape)}")
                pixels = pixels.to(device=device, dtype=torch.float32)
                torch.npu.synchronize(device)
                forward_start = time.perf_counter()
                logits = model(pixel_values=pixels).logits
                torch.npu.synchronize(device)
                forward_seconds += time.perf_counter() - forward_start
                if (
                    logits.device != device
                    or logits.dtype != torch.float32
                    or tuple(logits.shape) != (len(indices), 1000)
                ):
                    raise RuntimeError(
                        f"Unexpected output device or shape: {logits.device}, {tuple(logits.shape)}"
                    )
                if batches == 0:
                    result["execution"].update(
                        input_device=str(pixels.device),
                        output_device=str(logits.device),
                        first_input_shape=list(pixels.shape),
                        first_output_shape=list(logits.shape),
                    )
                cpu_logits = logits.float().cpu()
                if not torch.isfinite(cpu_logits).all().item():
                    raise RuntimeError(
                        f"Nonfinite logits for images {[samples[i][0] for i in indices]}"
                    )
                ranked_ids, ranked_scores = top5_predictions(cpu_logits)
                for index, top_ids, top_scores in zip(
                    indices, ranked_ids, ranked_scores
                ):
                    name, target = samples[index]
                    prediction, score = top_ids[0], top_scores[0]
                    correct = int(prediction == target)
                    top5_correct = int(target in top_ids)
                    writer.writerow(
                        [
                            name,
                            target,
                            synsets[target],
                            labels[target],
                            prediction,
                            synsets[prediction],
                            labels[prediction],
                            score,
                            correct,
                            json.dumps(top_ids),
                            json.dumps([synsets[i] for i in top_ids]),
                            json.dumps(
                                [labels[i] for i in top_ids], ensure_ascii=False
                            ),
                            json.dumps(top_scores),
                            top5_correct,
                        ]
                    )
                    result["evaluated_count"] += 1
                    result["correct_count"] += correct
                    result["top5_correct_count"] += top5_correct
                stream.flush()
                batches += 1
                if batches % args.progress_every == 0 or result[
                    "evaluated_count"
                ] == len(samples):
                    elapsed = time.perf_counter() - started
                    count = result["evaluated_count"]
                    eta = elapsed / count * (len(samples) - count)
                    log(
                        f"Progress {count}/{len(samples)}; top1_so_far={100 * result['correct_count'] / count:.3f}%; top5_so_far={100 * result['top5_correct_count'] / count:.3f}%; elapsed={elapsed:.1f}s; ETA={eta:.1f}s"
                    )
                del pixels, logits
        elapsed = time.perf_counter() - started
    if result["evaluated_count"] != len(samples):
        raise RuntimeError("Evaluation ended without processing every selected image")
    worker_records = [
        json.loads((output / "worker_threads" / f"worker_{i}.json").read_text())
        for i in range(args.workers)
    ]
    for i, record in enumerate(worker_records):
        if (
            record["worker_id"],
            record["cpu_threads"],
            record["cpu_interop_threads"],
        ) != (i, 1, 1):
            raise RuntimeError(
                "Actual DataLoader worker thread settings differ from 1/1"
            )
    result["settings"]["worker_thread_records"] = worker_records
    count = result["evaluated_count"]
    forward_ms_per_image = 1000 * forward_seconds / count
    result.update(
        {
            "status": "completed",
            "top1_accuracy_percent": 100 * result["correct_count"] / count,
            "top5_accuracy_percent": 100 * result["top5_correct_count"] / count,
            "timing": {
                "forward_seconds": forward_seconds,
                "forward_ms_per_image": forward_ms_per_image,
                "mean_forward_ms_per_image": forward_ms_per_image,
                "measured_batches": batches,
                "timed_images": count,
                "unit": "ms/image",
                "averaging": "Total measured forward seconds * 1000 / evaluated image count; includes the final partial batch, excludes warmup.",
                "forward_scope": "Wall time per model forward with NPU synchronization immediately before the timer and after the forward; excludes input transfer, decode, preprocessing, postprocessing and result writes.",
            },
        }
    )
    publish_score_bundle(output, result, samples, labels, publish)
    (output / "inference_output.json").write_text(
        json.dumps(
            {
                "state": "completed",
                "task": "classification",
                "bundles": ["standardized_classification"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    log(
        f"Completed: Top-1={result['top1_accuracy_percent']:.4f}%; Top-5={result['top5_accuracy_percent']:.4f}%; mean_forward={result['timing']['forward_ms_per_image']:.4f} ms/image"
    )


def main():
    args = parse_args()
    output = args.output_dir or MODEL_ROOT / "result" / ("run_smoke" if args.limit is not None else "run_910b_001")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite run directory: {output}")
    if not output.is_relative_to((MODEL_ROOT / "result").resolve()):
        raise ValueError("Output must be inside this model's result directory")
    output.mkdir(parents=True, exist_ok=False)
    (output / "evaluator_source.py").write_bytes(Path(__file__).read_bytes())
    result = {
        "status": "running",
        "started_at": now(),
        "evaluated_count": 0,
        "correct_count": 0,
        "top1_accuracy_percent": None,
        "top5_correct_count": 0,
        "top5_accuracy_percent": None,
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "output_dir": str(output),
        "failure_policy": "Stop on any invalid input, decode error or runtime failure; never silently skip images.",
    }
    code = 0
    with (output / "run.log").open("x", encoding="utf-8") as stream:

        def log(message):
            line = f"[{now()}] {message}"
            print(line, flush=True)
            stream.write(line + "\n")
            stream.flush()

        log(f"Output directory: {output}")
        try:
            run_inference(args, result, log, output)
            subprocess.run([sys.executable, str(MODEL_ROOT.parents[2] / "evaluate.py"), "--run-dir", str(output)], check=True)
        except (Exception, KeyboardInterrupt) as exc:
            code = 1
            result["status"] = "failed"
            result["top1_accuracy_percent"] = None
            result["top5_accuracy_percent"] = None
            result["error"] = f"{type(exc).__name__}: {exc}"
            log(traceback.format_exc())
        finally:
            result["finished_at"] = now()
            (output / "summary.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            log(f"Summary: {output / 'summary.json'}")
    return code


if __name__ == "__main__":
    sys.exit(main())
