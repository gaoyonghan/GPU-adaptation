#!/usr/bin/env python3
"""Run locally supplied ViT CIFAR-10 on Ascend NPU and publish a project classification scoring bundle."""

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

MODEL_ID = "aaraki/vit-base-patch16-224-in21k-finetuned-cifar10"
MODEL_REVISION = None
MODEL_HASHES = {
    "config.json": "efb7893468f2250d3934d897feaebeea59394e6270acaa2996ff552a67173daf",
    "preprocessor_config.json": "af4eb4d79cf61b47010fc0bc9352ee967579c417423b4917188d809b7e048948",
    "pytorch_model.bin": "5e738962ed1175c80087a29447e899372301113b4995a6fbe1127ad2a53d7ac4",
}
MODEL_CONFIG = {
    "model_type": "vit",
    "image_size": 224,
    "patch_size": 16,
    "hidden_size": 768,
    "num_hidden_layers": 12,
    "num_attention_heads": 12,
}
MODEL_ROOT = Path(__file__).resolve().parent
DATASET_DIR = MODEL_ROOT.parents[3] / "dataset" / "cifar-10-batches-py"
CIFAR_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
DATASET_HASHES = {
    "test_batch": "f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831",
    "batches.meta": "f962466ef690d46b226450fb9aadc74ba4bc64a76aa526b5827fe4bc5c7125cb",
}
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


def load_cifar10(root):
    """Read the official CIFAR-10 test batch after verifying file hashes."""
    import pickle

    import numpy as np

    for name, expected in DATASET_HASHES.items():
        if sha256(root / name) != expected:
            raise ValueError("CIFAR-10 file hash mismatch: " + name)
    with (root / "batches.meta").open("rb") as stream:
        metadata = pickle.load(stream, encoding="latin1")
    if metadata["label_names"] != CIFAR_CLASSES:
        raise ValueError("Unexpected CIFAR-10 class order")
    with (root / "test_batch").open("rb") as stream:
        batch = pickle.load(stream, encoding="latin1")
    pixels = batch["data"]
    targets = batch["labels"]
    filenames = batch["filenames"]
    if pixels.shape != (10000, 3072) or pixels.dtype != np.uint8:
        raise ValueError("Expected 10000 CIFAR-10 RGB test images")
    if len(targets) != 10000 or len(filenames) != 10000:
        raise ValueError("CIFAR-10 image and label coverage differ")
    if Counter(targets) != Counter({i: 1000 for i in range(10)}):
        raise ValueError("Expected 1000 test images per CIFAR-10 class")
    images = pixels.reshape(10000, 3, 32, 32).transpose(0, 2, 3, 1).copy()
    samples = [(f"test_batch/{i:05d}", int(target)) for i, target in enumerate(targets)]
    return images, samples, filenames


def select_samples(samples, expected, limit, seed):
    if len(samples) != expected:
        raise ValueError(
            f"Expected {expected} images, found {len(samples)}; check the dataset/manifest"
        )
    counts = Counter(target for _, target in samples)
    if expected == 10000 and (len(counts) != 10 or set(counts.values()) != {1000}):
        raise ValueError("Full CIFAR-10 test requires 10 classes with 1000 images each")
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
    def __init__(self, images, samples):
        self.images = images
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from PIL import Image

        sample_id, _ = self.samples[index]
        source_index = int(sample_id.rsplit("/", 1)[1])
        return index, Image.fromarray(self.images[source_index])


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
    parser.add_argument("--data-root", "--dataset", type=Path, default=DATASET_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_ROOT / "weights")
    parser.add_argument("--dataset-name", default="CIFAR-10 test")
    parser.add_argument("--expected-samples", type=int, default=10000)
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
        10000,
        32,
        4,
        1,
    ):
        parser.error(
            "Fixed classification settings require expected-samples=10000, batch-size=32, workers=4, warmup=1; use --limit only for a smoke subset"
        )
    return args


def validate_model_config(config, expected):
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(
                f"Model configuration differs: {key}: {config.get(key)} != {value}"
            )


def publish_score_bundle(output, result, samples, labels, publish):
    raw = output / "predictions.csv"
    predictions = []
    with raw.open(encoding="utf-8", newline="") as stream:
        for (sample_id, target), row in zip(
            samples, csv.DictReader(stream), strict=True
        ):
            if row["sample_id"] != sample_id or int(row["target_id"]) != target:
                raise ValueError(
                    "Prediction and independent CIFAR-10 label disagree: " + sample_id
                )
            ranking = json.loads(row["top5_ids"])
            if len(ranking) != 5:
                raise ValueError("Missing native Top-5 ranking: " + sample_id)
            predictions.append(
                dict(
                    sample_id=sample_id,
                    prediction=int(row["predicted_id"]),
                    topk=ranking,
                    scores=json.loads(row["top5_scores"]),
                )
            )
    annotation = dict(
        schema="model-eval/classification-annotations/v1",
        categories=[dict(id=i, name=labels[i]) for i in sorted(labels)],
        samples=[dict(sample_id=name, label=target) for name, target in samples],
    )
    dataset = result["dataset"]
    metadata = dict(
        model=dict(model_id=MODEL_ID, revision=MODEL_REVISION),
        dataset=dict(dataset, id="cifar10", split="test"),
        qualification="CIFAR-10 full test"
        if dataset["coverage"] == "all_indexed_images"
        else "CIFAR-10 smoke subset",
        source=dict(
            predictions=dict(path=str(raw), sha256=sha256(raw)),
            ground_truth=dict(
                kind="official_cifar10_test_batch",
                path=dataset["manifest"],
                sha256=dataset["manifest_sha256"],
            ),
            class_names=dict(
                path=dataset["class_metadata"], sha256=dataset["class_metadata_sha256"]
            ),
            model_file_sha256=result["model_file_sha256"],
            evaluator_source_sha256=result["script_sha256"],
        ),
        native_execution=[dict(result["execution"], settings=result["settings"])],
        timing=result["timing"],
        conversion=dict(
            sample_id="test_batch/original_zero_based_row",
            ranking="native_saved_order",
            class_mapping="canonical_cifar10_class_ids",
            category_names="official batches.meta label_names",
            dropped_samples=0,
        ),
    )
    bundle = output / "standardized_classification"
    publish(bundle, annotation, predictions, metadata)
    result["scoring_bundle"] = str(bundle)


def run_inference(args, result, log, output):
    root = args.data_root.resolve()
    model_dir = args.model_dir.resolve()
    image_size = 224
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
            "Model checksum manifest does not identify the uploaded ViT CIFAR-10"
        )
    hashes = {name: sha256(model_dir / name) for name in sorted(MODEL_HASHES)}
    if hashes != expected_hashes:
        raise ValueError("Model file hashes differ from the verified manifest")
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    validate_model_config(config, MODEL_CONFIG)
    labels = {int(index): label for index, label in config["id2label"].items()}
    if set(labels) != set(range(10)):
        raise ValueError("Model config must define class IDs 0..9")
    if [labels[i] for i in range(10)] != CIFAR_CLASSES:
        raise ValueError(
            "Model label order differs from the official CIFAR-10 class order"
        )
    labels = {i: CIFAR_CLASSES[i] for i in range(10)}
    images, indexed, filenames = load_cifar10(root)
    samples = select_samples(indexed, args.expected_samples, args.limit, args.seed)
    digest = hashlib.sha256()
    for name, target in indexed:
        digest.update(json.dumps([name, target]).encode() + b"\n")
    result.update(
        {
            "model_id": MODEL_ID,
            "verified_model_revision": MODEL_REVISION,
            "model_dir": str(model_dir),
            "model_file_sha256": hashes,
            "script_sha256": sha256(__file__),
            "model_declared_id2label": config["id2label"],
            "dataset": {
                "name": args.dataset_name,
                "root": str(root),
                "layout": "cifar10_python_batches",
                "manifest": str(root / "test_batch"),
                "manifest_sha256": sha256(root / "test_batch"),
                "class_metadata": str(root / "batches.meta"),
                "class_metadata_sha256": sha256(root / "batches.meta"),
                "indexed_count": len(indexed),
                "selected_count": len(samples),
                "indexed_class_count": 10,
                "coverage": "all_indexed_images"
                if len(samples) == len(indexed)
                else "random_subset",
                "subset_seed": args.seed if args.limit is not None else None,
                "index_sha256": digest.hexdigest(),
                "index_hash_scope": "Ordered original test row identities and class IDs; test_batch hash covers pixels.",
            },
            "preprocessing": {
                "source": "local preprocessor_config.json",
                "original_shape": [3, 32, 32],
                "input_shape": [3, image_size, image_size],
                "rgb": True,
                "random_augmentation": False,
            },
        }
    )
    with (output / "samples.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["sample_id", "source_index", "original_filename", "class_id", "class_name"]
        )
        for name, target in samples:
            source_index = int(name.rsplit("/", 1)[1])
            writer.writerow(
                [name, source_index, filenames[source_index], target, labels[target]]
            )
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
    from transformers import AutoImageProcessor, ViTForImageClassification

    if not torch.npu.is_available() or args.device >= torch.npu.device_count():
        raise RuntimeError(f"NPU device {args.device} is unavailable")
    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    processor = AutoImageProcessor.from_pretrained(
        str(model_dir), local_files_only=True, use_fast=False
    )
    result["preprocessing"]["processor_configuration"] = processor.to_dict()
    model, loading = ViTForImageClassification.from_pretrained(
        str(model_dir),
        local_files_only=True,
        use_safetensors=False,
        output_loading_info=True,
        attn_implementation="eager",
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
    dataset = ImageDataset(images, samples)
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
                logits.shape != (1, 10)
                or logits.device != device
                or logits.dtype != torch.float32
                or not torch.isfinite(logits).all().item()
            ):
                raise RuntimeError("Single-image probe returned invalid logits")
            result["single_image_check"] = {
                "sample_id": samples[names[0]][0],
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
            "sample_id",
            "target_id",
            "target_label",
            "predicted_id",
            "predicted_label",
            "score",
            "correct",
            "top5_ids",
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
                    or tuple(logits.shape) != (len(indices), 10)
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
                            labels[target],
                            prediction,
                            labels[prediction],
                            score,
                            correct,
                            json.dumps(top_ids),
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
