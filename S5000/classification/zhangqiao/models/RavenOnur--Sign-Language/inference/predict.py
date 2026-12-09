#!/usr/bin/env python3
"""Run locally supplied Sign Language MNIST ViT classifier on S5000 and publish a project classification scoring bundle."""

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
import time
import traceback
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

MODEL_ID = "RavenOnur/Sign-Language"
MODEL_REVISION = None
MODEL_HASHES = {
    "config.json": "542c043b1c72df1884151c0e151241ac239d7490da6cb1f56a0b1b277876c3b9",
    "preprocessor_config.json": "a34861a24e781942424ad790b82bc99348404a2e64ea882de88c40905851698d",
    "pytorch_model.bin": "aa6e3bfb2757e4ac00707c4e1a0d0917e3abbe525becb1add22dcb3a2aba4f8a",
}
MODEL_CONFIG = {
    "model_type": "vit",
    "image_size": 224,
    "patch_size": 16,
    "hidden_size": 768,
    "num_hidden_layers": 12,
    "num_attention_heads": 12,
}
MODEL_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = MODEL_ROOT.parents[3] / "dataset" / "Sign_Language_MNIST"
LABELS = {
    0: "A",
    1: "B",
    10: "L",
    11: "M",
    12: "N",
    13: "O",
    14: "P",
    15: "Q",
    16: "R",
    17: "S",
    18: "T",
    19: "U",
    2: "C",
    20: "V",
    21: "W",
    22: "X",
    23: "Y",
    3: "D",
    4: "E",
    5: "F",
    6: "G",
    7: "H",
    8: "I",
    9: "K",
}
DATASET_MANIFEST_HASH = (
    "d05cff013a997cf15803f6c1107764bdc7065e23f1c810515e63d97647c30789"
)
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


def load_sign_test(root):
    import numpy as np

    manifest = MODEL_ROOT / "inference/dataset_manifest.json"
    if sha256(manifest) != DATASET_MANIFEST_HASH:
        raise ValueError("Dataset manifest changed")
    data = json.loads(manifest.read_text())
    binding = data["binding"]
    path = root / binding["file"]
    if sha256(path) != binding["sha256"]:
        raise ValueError("Test CSV differs from MLU590 reference")
    if [LABELS[i] for i in range(24)] != list("ABCDEFGHIKLMNOPQRSTUVWXY"):
        raise ValueError("Wrong model letter order")
    images = []
    samples = []
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != ["label"] + [f"pixel{i}" for i in range(1, 785)]:
            raise ValueError("Wrong test CSV header")
        for i, row in enumerate(reader):
            if len(row) != 785:
                raise ValueError("Wrong CSV row width")
            original = int(row[0])
            entry = binding["mapping"].get(str(original))
            if (
                entry is None
                or entry["letter"] != chr(65 + original)
                or LABELS[entry["model_id"]] != entry["letter"]
            ):
                raise ValueError("Invalid alphabet-to-model mapping")
            values = [int(v) for v in row[1:]]
            if not all(0 <= v <= 255 for v in values):
                raise ValueError("Pixel outside uint8 range")
            pixels = np.asarray(values, dtype=np.uint8).reshape(28, 28)
            record = dict(
                sample_id=f"test:{i:08d}",
                source_row=i,
                dataset_label=original,
                letter=entry["letter"],
                label=entry["model_id"],
                pixel_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
            )
            if i >= len(data["samples"]) or record != data["samples"][i]:
                raise ValueError("CSV row identity, label or pixels differ")
            images.append(pixels)
            samples.append((record["sample_id"], record["label"]))
    if len(samples) != 7172:
        raise ValueError("Require all 7172 test rows")
    return (
        np.stack(images),
        samples,
        [f"{binding['file']}::row_{i:08d}" for i in range(len(samples))],
    )


def select_samples(samples, expected, limit, seed):
    if len(samples) != expected:
        raise ValueError(
            f"Expected {expected} images, found {len(samples)}; check the dataset/manifest"
        )
    counts = Counter(target for _, target in samples)
    if expected == 7172 and (
        counts
        != Counter(
            {
                6: 348,
                5: 247,
                9: 331,
                0: 331,
                3: 245,
                20: 346,
                13: 246,
                7: 436,
                8: 288,
                11: 394,
                4: 498,
                21: 206,
                2: 310,
                14: 347,
                1: 432,
                12: 291,
                18: 248,
                17: 246,
                22: 267,
                16: 144,
                19: 266,
                15: 164,
                10: 209,
                23: 332,
            }
        )
    ):
        raise ValueError("Test class support differs from frozen MLU590 binding")
    if limit is not None:
        if not 1 <= limit <= len(samples):
            raise ValueError("--limit must be between 1 and the indexed image count")
        indices = sorted(random.Random(seed).sample(range(len(samples)), limit))
        return [samples[index] for index in indices]
    return samples


def top5_predictions(logits):
    """Preserve native torch.topk order and unmodified logit scores, as on MLU590."""
    if logits.ndim != 2 or logits.shape[1] != 24:
        raise ValueError("Expected twenty-four native logits per image")
    scores, indices = logits.topk(5, dim=-1)
    return indices.cpu().tolist(), scores.cpu().tolist()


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
        self.images, self.samples = images, samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from PIL import Image

        sample_id, _ = self.samples[index]
        row = int(sample_id.split(":")[1])
        return index, Image.fromarray(self.images[row]).convert("RGB")


class ImageCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, rows):
        indices, images = zip(*rows)
        pixels = self.processor(images=list(images), return_tensors="pt")[
            "pixel_values"
        ]
        return list(indices), pixels


def musa_device_index(value):
    """Parse a MUSA device given as N or musa:N."""
    index = value.removeprefix("musa:")
    if not index.isascii() or not index.isdecimal():
        raise argparse.ArgumentTypeError("Expected a device index or musa:N")
    return int(index)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", "--dataset", type=Path, default=DATASET_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_ROOT / "weights")
    parser.add_argument("--dataset-name", default="Sign Language MNIST test")
    parser.add_argument("--expected-samples", type=int, default=7172)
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
    parser.add_argument("--device", type=musa_device_index, default=1)
    parser.add_argument(
        "--warmup",
        type=int,
        default=0,
        help="Warmup batches, excluded from accuracy and timing",
    )
    parser.add_argument(
        "--progress-every", type=int, default=10, help="Print progress every N batches"
    )
    parser.add_argument(
        "--output-dir",
        "--output-root",
        type=Path,
        help="Must not exist; default: result/run_001",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate paths, labels and model hashes without loading torch",
    )
    parser.add_argument("--runtime", choices=("native",), default="native")
    parser.add_argument("--phase", choices=("full", "smoke"))
    args = parser.parse_args()
    if args.phase == "full" and args.limit is not None:
        parser.error("--phase full cannot be combined with --limit")
    if args.phase == "smoke" and args.limit is None:
        args.limit = 32
    if (
        min(args.expected_samples, args.batch_size, args.progress_every) < 1
        or min(args.workers, args.device, args.warmup) < 0
    ):
        parser.error(
            "Counts and batch size must be positive; workers, device and warmup must be nonnegative"
        )
    if (args.expected_samples, args.batch_size, args.workers, args.warmup) != (
        7172,
        32,
        4,
        0,
    ):
        parser.error(
            "Fixed classification settings require expected-samples=7172, batch-size=32, workers=4, warmup=0; use --limit only for a smoke subset"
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
                    "Prediction and independent folder label disagree: " + sample_id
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
        dataset=dict(dataset, id="datamunge/sign-language-mnist", split="test"),
        qualification="Alternative labeled dataset test split; original author train/test data and overlap unverified",
        source=dict(
            predictions=dict(path=str(raw), sha256=sha256(raw)),
            ground_truth=dict(
                kind="test_csv_label_column_and_alphabet_mapping",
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
            sample_id="original_test_csv_zero_based_row",
            ranking="native_saved_order",
            score_type="logits",
            class_mapping="source_alphabet_index_to_letter_to_model_id",
            category_names="model letter names matched against CSV alphabet labels",
            dropped_samples=0,
        ),
    )
    bundle = output / "standardized_classification"
    publish(bundle, annotation, predictions, metadata)
    result["scoring_bundle"] = str(bundle)


def evaluate(args, result, log, output):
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
            "Model checksum manifest does not identify the uploaded Sign Language ViT"
        )
    hashes = {name: sha256(model_dir / name) for name in sorted(MODEL_HASHES)}
    if hashes != expected_hashes:
        raise ValueError("Model file hashes differ from the verified manifest")
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    validate_model_config(config, MODEL_CONFIG)
    labels = {int(index): label for index, label in config["id2label"].items()}
    if labels != LABELS or set(labels) != set(range(24)):
        raise ValueError("Model config must define class IDs 0..23")
    labels = dict(LABELS)
    images, indexed, filenames = load_sign_test(root)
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
                "layout": "csv_28x28_grayscale",
                "source_shape": [28, 28],
                "rgb_conversion": "replicate grayscale to RGB",
                "test_csv_split_verified": True,
                "author_original_split_verified": False,
                "test_csv_sha256": json.loads(
                    (MODEL_ROOT / "inference/dataset_manifest.json").read_text()
                )["binding"]["sha256"],
                "reference_eval_images": 7172,
                "manifest": str(MODEL_ROOT / "inference/dataset_manifest.json"),
                "manifest_sha256": DATASET_MANIFEST_HASH,
                "class_metadata": str(model_dir / "config.json"),
                "class_metadata_sha256": sha256(model_dir / "config.json"),
                "indexed_count": len(indexed),
                "selected_count": len(samples),
                "indexed_class_count": 24,
                "model_output_class_count": 24,
                "indexed_class_support": dict(
                    sorted(Counter(target for _, target in indexed).items())
                ),
                "coverage": "all_indexed_images"
                if len(samples) == len(indexed)
                else "random_subset",
                "subset_seed": args.seed if args.limit is not None else None,
                "index_sha256": digest.hexdigest(),
                "index_hash_scope": "Original test CSV row order and explicitly mapped model IDs; manifest binds CSV SHA256 and per-row 28x28 grayscale pixel SHA256.",
            },
            "preprocessing": {
                "source": "local preprocessor_config.json",
                "original_shape": "variable",
                "input_shape": [3, image_size, image_size],
                "rgb": True,
                "random_augmentation": False,
            },
        }
    )
    source_indices = {name: i for i, (name, _) in enumerate(indexed)}
    with (output / "samples.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["sample_id", "source_index", "original_filename", "class_id", "class_name"]
        )
        for name, target in samples:
            source_index = source_indices[name]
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
    import torch_musa
    from classification import publish

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    import transformers
    from torch.utils.data import DataLoader
    from transformers import AutoImageProcessor, ViTForImageClassification

    if not torch.musa.is_available() or args.device >= torch.musa.device_count():
        raise RuntimeError(f"MUSA device {args.device} is unavailable")
    torch.musa.set_device(args.device)
    device = torch.device(f"musa:{args.device}")
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False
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
        raise RuntimeError("Model parameters are not all on the selected MUSA device")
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
                "backend": "musa",
                "model_parameter_device": str(next(model.parameters()).device),
                "model_parameter_dtype": str(next(model.parameters()).dtype),
            },
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "torch": torch.__version__,
                "torch_musa": torch_musa.__version__,
                "transformers": transformers.__version__,
                "numpy": np.__version__,
                "pillow": PIL.__version__,
            },
            "gpu": {
                "name": torch.musa.get_device_name(args.device),
                "device": str(device),
                "visible_count": torch.musa.device_count(),
            },
            "settings": {
                "dtype": "float32",
                "execution_mode": "eager",
                "batch_size": args.batch_size,
                "workers": args.workers,
                "warmup_batches": args.warmup,
                "amp_enabled": False,
                "matmul_allow_tf32": bool(torch.backends.musa.matmul.allow_tf32),
                "mudnn_allow_tf32": bool(torch.backends.mudnn.allow_tf32),
                "cpu_threads": torch.get_num_threads(),
                "cpu_interop_threads": torch.get_num_interop_threads(),
            },
            "metrics": {
                "top1": "Highest-scoring class equals the canonical target ID",
                "top5": "Canonical target ID is present among the five highest-scoring classes",
                "ranking": "Native torch.topk order and raw logits, matching MLU590",
            },
            "prediction_schema_version": 2,
        }
    )
    log(f"Host: {socket.gethostname()}; PID: {os.getpid()}; Python: {sys.executable}")
    log(
        f"GPU: {result['gpu']['name']} ({device}); FP32, eager, batch size {args.batch_size}"
    )
    with torch.inference_mode():
        if args.warmup:
            _, warm_pixels = collator(
                [dataset[i] for i in range(min(args.batch_size, len(dataset)))]
            )
            warm_pixels = warm_pixels.to(device=device, dtype=torch.float32)
            for _ in range(args.warmup):
                model(pixel_values=warm_pixels)
            torch.musa.synchronize()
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
                torch.musa.synchronize()
                forward_start = time.perf_counter()
                logits = model(pixel_values=pixels).logits
                torch.musa.synchronize()
                forward_seconds += time.perf_counter() - forward_start
                if (
                    logits.device != device
                    or logits.dtype != torch.float32
                    or tuple(logits.shape) != (len(indices), 24)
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
                ranked_ids, ranked_scores = top5_predictions(logits)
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
    binding = json.loads((MODEL_ROOT / "inference/dataset_manifest.json").read_text())[
        "binding"
    ]
    if sha256(root / binding["file"]) != binding["sha256"]:
        raise ValueError("Test CSV changed during inference")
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
    result.update(
        {
            "status": "completed",
            "top1_accuracy_percent": 100 * result["correct_count"] / count,
            "top5_accuracy_percent": 100 * result["top5_correct_count"] / count,
            "timing": {
                "forward_seconds": forward_seconds,
                "forward_ms_per_image": 1000 * forward_seconds / count,
                "mean_forward_ms_per_image": 1000 * forward_seconds / count,
                "measured_batches": batches,
                "timed_images": count,
                "unit": "ms/image",
                "averaging": "Total measured forward seconds * 1000 / evaluated image count; includes the final partial batch and first model forward; no extra warmup, matching MLU590.",
                "forward_scope": "Wall time per model forward with MUSA synchronization immediately before the timer and after the forward; excludes input transfer, decode, preprocessing, postprocessing and result writes.",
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
    output = args.output_dir or MODEL_ROOT / "result" / "run_001"
    output = output.resolve()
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
            evaluate(args, result, log, output)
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
