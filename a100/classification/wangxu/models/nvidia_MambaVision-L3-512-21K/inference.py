#!/usr/bin/env python3
"""Run pinned NVIDIA MambaVision-L3-512-21K on A100 and publish a project classification scoring bundle."""

import argparse
import csv
import io
import hashlib
import json
import platform
import functools
import os
import socket
import random
import re
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

MODEL_ID = "nvidia/MambaVision-L3-512-21K"
MODEL_REVISION = "53a5d46c043cd3f7b0baae3acc9489df6fb7533e"
MODEL_HASHES = {
    "config.json": "dfb1e3f200d84c66600639538545d8d78de43305971cfa3c3c2e2ec583872211",
    "model.safetensors": "964f86be9c74d046842f431ac27fd938ab7bb544eee14a96a7e5bf71f1e15ac0",
}
MODEL_CONFIG = {
    "model_type": "mambavision", "depths": [3, 3, 20, 10],
    "window_size": [8, 8, 32, 16], "dim": 256, "in_dim": 64,
}
MODEL_ROOT = Path(__file__).resolve().parent
DATASET_DIR = MODEL_ROOT.parents[3] / "dataset" / "imagenet-1k"
MANIFEST_SHA = 'f7736117da2825dc0c721dcd41b28d8ea0dccd045acf7b9eb85c0c510748d0b5'
SAMPLE_SHA = '4adf0df5593eadf40fbd569d653adaa7ffbd213945412ff6fd30750cfb153e4c'
INDEX_SHA = 'b566043ad81009b6819daebe63f9a14fcb4b71c357d6ac9e343be82f6ff16fb7'
SYNSETS_SHA256 = "70002b0ff5de60a3a17a82dbfcff291931f96225ddf941ad2e182fc39e183d15"
EXTENSIONS = {".jpeg", ".jpg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SHANGHAI = timezone(timedelta(hours=8))
for thread_variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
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
        raise ValueError("Synset mapping hash differs from the pinned ImageNet-1k mapping")
    names = Path(path).read_text(encoding="utf-8").splitlines()
    if len(names) != 1000 or len(set(names)) != 1000:
        raise ValueError("Synset mapping must contain exactly 1000 unique entries")
    return names


def build_samples(root, synsets, manifest=None):
    if manifest is None or sha256(manifest) != MANIFEST_SHA:
        raise ValueError("ImageNet validation CSV differs from the pinned S5000 manifest")
    by_synset = {name: index for index, name in enumerate(synsets)}
    samples, expected_sha = [], {}
    with Path(manifest).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["file_name"]
            target = by_synset[row["wnid"]]
            if (Path(name).name != name or Path(name).suffix.lower() not in EXTENSIONS
                    or name in expected_sha or target != int(row["class_id"])
                    or not re.fullmatch(r"[0-9a-f]{64}", row["image_sha256"])):
                raise ValueError(f"Invalid input record: {name}")
            samples.append((name, target))
            expected_sha[name] = row["image_sha256"]
    return samples, expected_sha


def select_samples(samples, expected, limit, seed):
    if len(samples) != expected:
        raise ValueError(f"Expected {expected} images, found {len(samples)}; check the dataset/manifest")
    counts = Counter(target for _, target in samples)
    if expected == 50000 and (len(counts) != 1000 or set(counts.values()) != {50}):
        raise ValueError("Full ImageNet-1k validation requires 1000 classes with 50 images each")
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
    record = {"worker_id": worker_id, "pid": os.getpid(),
              "cpu_threads": torch.get_num_threads(),
              "cpu_interop_threads": torch.get_num_interop_threads()}
    if (record["cpu_threads"], record["cpu_interop_threads"]) != (1, 1):
        raise RuntimeError("DataLoader worker thread settings differ from 1/1")
    folder = Path(output_dir) / "worker_threads"
    folder.mkdir(exist_ok=True)
    (folder / f"worker_{worker_id}.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8")


class ImageDataset:
    def __init__(self, root, samples, expected_sha):
        self.root = root
        self.samples = samples
        self.expected_sha = expected_sha

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from PIL import Image

        name, _ = self.samples[index]
        try:
            with os.fdopen(os.open(self.root / name, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
                payload = stream.read()
            if hashlib.sha256(payload).hexdigest() != self.expected_sha[name]:
                raise ValueError(f"Image SHA-256 mismatch: {name}")
            with Image.open(io.BytesIO(payload)) as image:
                rgb = image.convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Unable to decode image: {name}") from exc
        return index, rgb, len(payload)


class ImageCollator:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, rows):
        import torch

        indices, images, sizes = zip(*rows)
        pixels = torch.stack([self.transform(image) for image in images])
        return list(indices), pixels, sizes


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATASET_DIR / "val")
    parser.add_argument("--manifest", type=Path, default=DATASET_DIR / "hf_labels.csv", help="CSV: file_name plus wnid or canonical 0-based class_id")
    parser.add_argument("--model-dir", type=Path, default=MODEL_ROOT / "weights")
    parser.add_argument("--synsets", type=Path, default=DATASET_DIR / "imagenet1k_synsets.txt")
    parser.add_argument("--dataset-name", default="ImageNet-1K validation")
    parser.add_argument("--expected-samples", type=int, default=50000)
    parser.add_argument("--limit", type=int, help="Evaluate a seeded random subset, not full validation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4, help="CPU loader workers; 0 runs in the main process")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=1, help="Warmup batches, excluded from accuracy and timing")
    parser.add_argument("--progress-every", type=int, default=10, help="Print progress every N batches")
    parser.add_argument("--output-dir", type=Path, help="Must not exist; default: result/eval_<Shanghai time>")
    parser.add_argument("--validate-only", action="store_true", help="Validate paths, labels and model hashes without loading torch")
    args = parser.parse_args()
    if (min(args.expected_samples, args.batch_size, args.progress_every) < 1
            or min(args.workers, args.warmup) < 0 or (args.device is not None and args.device < 0)):
        parser.error("Counts and batch size must be positive; workers, device and warmup must be nonnegative")
    if (args.expected_samples, args.batch_size, args.workers, args.warmup) != (50000, 32, 4, 1):
        parser.error("Fixed classification settings require expected-samples=50000, batch-size=32, workers=4, warmup=1; use --limit only for a smoke subset")
    return args


def validate_model_config(config, expected):
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Model configuration differs: {key}: {config.get(key)} != {value}")


def publish_score_bundle(output, result, samples, labels, publish):
    """Convert completed native predictions using the project's unchanged contract."""
    raw = output / "predictions.csv"
    predictions = []
    with raw.open(encoding="utf-8", newline="") as stream:
        for (sample_id, target), row in zip(samples, csv.DictReader(stream), strict=True):
            if row["file_name"] != sample_id or int(row["target_id"]) != target:
                raise ValueError(f"Prediction and selected ImageNet label disagree: {sample_id}")
            ranking = json.loads(row["top5_ids"])
            if len(ranking) != 5:
                raise ValueError(f"Missing native Top-5 ranking: {sample_id}")
            predictions.append(dict(sample_id=sample_id, prediction=int(row["predicted_id"]),
                                    topk=ranking, scores=json.loads(row["top5_scores"])))
    annotation = {
        "schema": "model-eval/classification-annotations/v1",
        "categories": [{"id": i, "name": labels[i]} for i in sorted(labels)],
        "samples": [{"sample_id": name, "label": target} for name, target in samples],
    }
    dataset = result["dataset"]
    metadata = {
        "model": {"model_id": result["model_id"], "revision": result["verified_model_revision"]},
        "dataset": dict(dataset, id="imagenet-1k", split="validation"),
        "qualification": ("ImageNet-1K full validation" if dataset["coverage"] == "all_indexed_images"
                          else "ImageNet-1K smoke subset"),
        "source": {
            "predictions": {"path": str(raw), "sha256": sha256(raw)},
            "ground_truth": {"kind": "independent_imagenet_manifest", "path": dataset["manifest"],
                             "sha256": dataset["manifest_sha256"]},
            "model_file_sha256": result["model_file_sha256"],
            "evaluator_source_sha256": result["script_sha256"],
            "model_source_sha256": result["model_source_sha256"],
        },
        "native_execution": [dict(result["execution"], settings=result["settings"])],
        "timing": result["timing"],
        "conversion": {"sample_id": "original_relative_image_path", "ranking": "native_saved_order",
                       "class_mapping": "canonical_imagenet_1k", "dropped_samples": 0},
    }
    bundle = output / "standardized_classification"
    publish(bundle, annotation, predictions, metadata)
    result["scoring_bundle"] = str(bundle)


def evaluate(args, result, log, output):
    root = args.data_root.resolve()
    model_dir = args.model_dir.resolve()
    image_size = 512
    synsets = load_synsets(args.synsets)
    checksum_file = model_dir / "model_files.sha256"
    lines = checksum_file.read_text(encoding="utf-8").splitlines()
    if f"# Revision: {MODEL_REVISION}" not in lines:
        raise ValueError("Model revision differs from the fixed MambaVision revision")
    expected_hashes = {}
    for line in lines:
        if not line or line.startswith("#"):
            continue
        digest, filename = line.split(maxsplit=1)
        if filename in expected_hashes or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid model checksum manifest")
        expected_hashes[filename] = digest
    if expected_hashes != MODEL_HASHES:
        raise ValueError("Model checksum manifest does not identify the pinned MambaVision")
    log("Checking model weights and config SHA-256.")
    hashes = {name: sha256(model_dir / name) for name in sorted(MODEL_HASHES)}
    if hashes != expected_hashes:
        raise ValueError("Model file hashes differ from the verified manifest")
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    validate_model_config(config, MODEL_CONFIG)
    labels = {int(index): label for index, label in config["id2label"].items()}
    if set(labels) != set(range(1000)):
        raise ValueError("Model config must define class IDs 0..999")
    indexed, expected_sha = build_samples(root, synsets, args.manifest)
    samples = select_samples(indexed, args.expected_samples, args.limit, args.seed)
    digest = hashlib.sha256()
    result.update({
        "model_id": MODEL_ID, "verified_model_revision": MODEL_REVISION,
        "model_dir": str(model_dir), "model_file_sha256": hashes,
        "script_sha256": sha256(__file__), "synsets_sha256": sha256(args.synsets),
        "dataset": {
            "name": args.dataset_name, "root": str(root),
            "layout": "csv_manifest" if args.manifest else "wnid_folders",
            "manifest": str(args.manifest.resolve()) if args.manifest else None,
            "manifest_sha256": sha256(args.manifest) if args.manifest else None,
            "indexed_count": len(indexed), "selected_count": len(samples),
            "indexed_class_count": len({target for _, target in indexed}),
            "coverage": "all_indexed_images" if len(samples) == len(indexed) else "random_subset",
            "subset_seed": args.seed if args.limit is not None else None,
            "index_sha256": None,
            "index_hash_scope": "Ordered relative paths, targets and byte sizes measured during reads.",
        },
        "preprocessing": {"source": "NVIDIA model card and local config.json", "input_shape": [3, image_size, image_size], "rgb": True, "random_augmentation": False},
    })
    with (output / "samples.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file_name", "wnid", "class_id"])
        writer.writerows((name, synsets[target], target) for name, target in samples)
    if args.limit is None and sha256(output / "samples.csv") != SAMPLE_SHA:
        raise ValueError("Full sample order or labels differ from S5000")
    log(f"Prepared {len(samples)} CSV rows; images will be SHA-256 verified as they are read.")
    if args.validate_only:
        result["status"] = "validated_only_no_inference"
        return

    sys.path.insert(0, str(MODEL_ROOT / "inference"))
    from classification import publish

    import numpy as np
    import PIL
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    import einops
    import timm
    import torchvision
    import transformers
    from timm.data.transforms_factory import create_transform
    from torch.utils.data import DataLoader
    vendor = MODEL_ROOT / "inference/mambavision_local"
    snapshot = output / "model_source"
    snapshot.mkdir()
    result["model_source_sha256"] = {}
    for name in ("configuration_mambavision.py", "modeling_mambavision.py", "selective_scan.py"):
        source = vendor / name
        copied = snapshot / name
        copied.write_bytes(source.read_bytes())
        result["model_source_sha256"][name] = sha256(copied)
    from mambavision_local.configuration_mambavision import MambaVisionConfig
    from mambavision_local.modeling_mambavision import Attention, MambaVisionModelForImageClassification

    if not torch.cuda.is_available() or args.device >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {args.device} is unavailable")
    device_index = args.device
    torch.cuda.set_device(device_index)
    device = torch.device(f"cuda:{device_index}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data_config = {
        "input_size": (3, image_size, image_size), "interpolation": "bilinear",
        "mean": config["mean"], "std": config["std"],
        "crop_mode": config["crop_mode"], "crop_pct": config["crop_pct"],
    }
    result["preprocessing"]["processor_configuration"] = data_config
    transform = create_transform(**data_config, is_training=False)
    model_config = MambaVisionConfig.from_pretrained(str(model_dir), local_files_only=True)
    model, loading = MambaVisionModelForImageClassification.from_pretrained(
        str(model_dir), config=model_config, local_files_only=True,
        use_safetensors=True, output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if loading.get(key):
            raise RuntimeError(f"Checkpoint {key}: {loading[key]}")
    attention = [layer for layer in model.modules() if isinstance(layer, Attention)]
    if not attention:
        raise RuntimeError("No NVIDIA attention modules found")
    for layer in attention:
        layer.fused_attn = False
    model.eval().to(device=device, dtype=torch.float32)
    validate_model_config(model.config.to_dict(), MODEL_CONFIG)
    if model.training or {p.dtype for p in model.parameters()} != {torch.float32}:
        raise RuntimeError("Actual model must use eval mode and FP32 parameters")
    if {parameter.device for parameter in model.parameters()} != {device}:
        raise RuntimeError("Model parameters are not all on the selected CUDA device")
    dataset = ImageDataset(root, samples, expected_sha)
    collator = ImageCollator(transform)
    loader_options = {"multiprocessing_context": "spawn"} if args.workers else {}
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                        collate_fn=collator, drop_last=False, pin_memory=False,
                        worker_init_fn=functools.partial(init_worker_threads, output_dir=str(output)), **loader_options)
    result.update({
        "execution": {"hostname": socket.gethostname(), "pid": os.getpid(),
                      "python_executable": sys.executable, "backend": "cuda",
                      "model_parameter_device": str(next(model.parameters()).device),
                      "model_parameter_dtype": str(next(model.parameters()).dtype)},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                        "transformers": transformers.__version__, "numpy": np.__version__, "pillow": PIL.__version__,
                        "einops": einops.__version__, "timm": timm.__version__, "torchvision": torchvision.__version__},
        "gpu": {"name": torch.cuda.get_device_name(device_index), "device": str(device),
                "visible_count": torch.cuda.device_count(),
                "selection": "explicit"},
        "settings": {"dtype": "float32", "execution_mode": "eager", "batch_size": args.batch_size,
                     "attention": "eager", "selective_scan": "pytorch_cuda_recurrence",
                     "workers": args.workers, "warmup_batches": args.warmup, "amp_enabled": False,
                     "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                     "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
                     "cpu_threads": torch.get_num_threads(),
                     "cpu_interop_threads": torch.get_num_interop_threads()},
        "metrics": {"top1": "Highest-scoring class equals the canonical target ID",
                    "top5": "Canonical target ID is present among the five highest-scoring classes",
                    "ranking": "Descending logits; exact ties choose lower canonical class ID first"},
        "prediction_schema_version": 2,
    })
    log(f"Host: {socket.gethostname()}; PID: {os.getpid()}; Python: {sys.executable}")
    log(f"GPU: {result['gpu']['name']} ({device}); FP32, eager, batch size {args.batch_size}; PyTorch/CUDA selective scan")
    with torch.inference_mode():
        if args.limit is not None:
            names, pixels, _ = collator([dataset[0]])
            logits = model(pixels.to(device=device, dtype=torch.float32))["logits"]
            torch.cuda.synchronize()
            if (logits.shape != (1, 1000) or logits.device != device or logits.dtype != torch.float32
                    or not torch.isfinite(logits).all().item()):
                raise RuntimeError("Single-image probe returned invalid logits")
            result["single_image_check"] = {
                "file_name": samples[names[0]][0], "top1_id": int(logits.argmax(dim=-1).item()),
            }
        if args.warmup:
            _, warm_pixels, _ = collator([dataset[i] for i in range(min(args.batch_size, len(dataset)))])
            warm_pixels = warm_pixels.to(device=device, dtype=torch.float32)
            for _ in range(args.warmup):
                model(warm_pixels)
            torch.cuda.synchronize()
            del warm_pixels
        forward_seconds = 0.0
        batches = 0
        started = time.perf_counter()
        fields = ["file_name", "target_id", "target_wnid", "target_label", "predicted_id",
                  "predicted_wnid", "predicted_label", "score", "correct",
                  "top5_ids", "top5_wnids", "top5_labels", "top5_scores", "top5_correct"]
        with (output / "predictions.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            for indices, pixels, sizes in loader:
                if tuple(pixels.shape[1:]) != (3, image_size, image_size):
                    raise RuntimeError(f"Unexpected input shape: {tuple(pixels.shape)}")
                pixels = pixels.to(device=device, dtype=torch.float32)
                torch.cuda.synchronize()
                forward_start = time.perf_counter()
                logits = model(pixels)["logits"]
                torch.cuda.synchronize()
                forward_seconds += time.perf_counter() - forward_start
                if logits.device != device or logits.dtype != torch.float32 or tuple(logits.shape) != (len(indices), 1000):
                    raise RuntimeError(f"Unexpected output device or shape: {logits.device}, {tuple(logits.shape)}")
                if batches == 0:
                    result["execution"].update(input_device=str(pixels.device), output_device=str(logits.device),
                                               first_input_shape=list(pixels.shape), first_output_shape=list(logits.shape))
                cpu_logits = logits.float().cpu()
                if not torch.isfinite(cpu_logits).all().item():
                    raise RuntimeError(f"Nonfinite logits for images {[samples[i][0] for i in indices]}")
                ranked_ids, ranked_scores = top5_predictions(cpu_logits)
                for index, size, top_ids, top_scores in zip(indices, sizes, ranked_ids, ranked_scores, strict=True):
                    if args.limit is None and index != result["evaluated_count"]:
                        raise ValueError("DataLoader sample order differs from the manifest")
                    name, target = samples[index]
                    digest.update(json.dumps([name, target, size], ensure_ascii=False).encode() + b"\n")
                    prediction, score = top_ids[0], top_scores[0]
                    correct = int(prediction == target)
                    top5_correct = int(target in top_ids)
                    writer.writerow([name, target, synsets[target], labels[target], prediction,
                                     synsets[prediction], labels[prediction], score, correct,
                                     json.dumps(top_ids), json.dumps([synsets[i] for i in top_ids]),
                                     json.dumps([labels[i] for i in top_ids], ensure_ascii=False),
                                     json.dumps(top_scores), top5_correct])
                    result["evaluated_count"] += 1
                    result["correct_count"] += correct
                    result["top5_correct_count"] += top5_correct
                stream.flush()
                batches += 1
                if batches % args.progress_every == 0 or result["evaluated_count"] == len(samples):
                    elapsed = time.perf_counter() - started
                    count = result["evaluated_count"]
                    eta = elapsed / count * (len(samples) - count)
                    log(f"Progress {count}/{len(samples)}; top1_so_far={100 * result['correct_count'] / count:.3f}%; top5_so_far={100 * result['top5_correct_count'] / count:.3f}%; elapsed={elapsed:.1f}s; ETA={eta:.1f}s")
                del pixels, logits
        elapsed = time.perf_counter() - started
    if result["evaluated_count"] != len(samples):
        raise RuntimeError("Evaluation ended without processing every selected image")
    worker_records = [json.loads((output / "worker_threads" / f"worker_{i}.json").read_text()) for i in range(args.workers)]
    for i, record in enumerate(worker_records):
        if (record["worker_id"], record["cpu_threads"], record["cpu_interop_threads"]) != (i, 1, 1):
            raise RuntimeError("Actual DataLoader worker thread settings differ from 1/1")
    result["settings"]["worker_thread_records"] = worker_records
    count = result["evaluated_count"]
    result.update({
        "status": "completed", "top1_accuracy_percent": 100 * result["correct_count"] / count,
        "top5_accuracy_percent": 100 * result["top5_correct_count"] / count,
        "timing": {
            "forward_seconds": forward_seconds,
            "forward_ms_per_image": 1000 * forward_seconds / count,
            "measured_batches": batches,
            "timed_images": count,
            "unit": "ms/image",
            "averaging": "Total measured forward seconds * 1000 / evaluated image count; includes the final partial batch, excludes warmup.",
            "forward_scope": "Wall time per model forward with CUDA synchronization immediately before the timer and after the forward; excludes input transfer, decode, preprocessing, postprocessing and result writes.",
        },
    })
    result["dataset"]["index_sha256"] = digest.hexdigest()
    result["dataset"]["verified_image_sha256_count"] = result["evaluated_count"]
    if args.limit is None and digest.hexdigest() != INDEX_SHA:
        raise ValueError("Ordered names, labels or image sizes differ from the S5000 full run")
    publish_score_bundle(output, result, samples, labels, publish)
    (output / "inference_output.json").write_text(json.dumps(
        {'state': 'completed', 'task': 'classification', 'bundles': ['standardized_classification']}, indent=2) + "\n", encoding="utf-8")
    log(f"Completed: Top-1={result['top1_accuracy_percent']:.4f}%; Top-5={result['top5_accuracy_percent']:.4f}%; mean_forward={result['timing']['forward_ms_per_image']:.4f} ms/image")


def main():
    args = parse_args()
    output = args.output_dir or MODEL_ROOT / "result" / datetime.now(SHANGHAI).strftime("full_a100_%Y%m%d_%H%M%S_%f")
    output = output.resolve()
    if not output.is_relative_to((MODEL_ROOT / "result").resolve()):
        raise ValueError("Output must be inside this model's result directory")
    output.mkdir(parents=True, exist_ok=False)
    (output / "evaluator_source.py").write_bytes(Path(__file__).read_bytes())
    result = {"status": "running", "started_at": now(), "evaluated_count": 0,
              "correct_count": 0, "top1_accuracy_percent": None,
              "top5_correct_count": 0, "top5_accuracy_percent": None,
              "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
              "output_dir": str(output), "failure_policy": "Stop on any invalid input, decode error or runtime failure; never silently skip images."}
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
            (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            log(f"Summary: {output / 'summary.json'}")
    return code


if __name__ == "__main__":
    sys.exit(main())
