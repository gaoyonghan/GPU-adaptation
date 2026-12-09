#!/usr/bin/env python3
"""Run pinned Food-101 or BEiT full-output classifier on S5000 and publish a project classification scoring bundle."""

import argparse
import csv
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


import io
SPEC = {'folder': 'microsoft_beit-base-patch16-224-pt22k-ft22k', 'task': 'beit', 'model': 'microsoft/beit-base-patch16-224-pt22k-ft22k', 'revision': '9da301148150e37e533abef672062fa49f6bda4f', 'count': 50000, 'classes': 21841, 'hashes': {'config.json': 'c89fa3be3e08f6408202a06f7cea8be4a209e108267c7b928a7d04b7d1276a85', 'preprocessor_config.json': '8d9e0452826c2ff5376b1ba1520d83046a26b00c98d787521fe1e046ca0262c8', 'pytorch_model.bin': 'c8caca90c227d6f47eb56be6b6ca0b10b6c28ddbfc821ac518651c574d91d4b0'}}
MODEL_ID = SPEC["model"]
MODEL_REVISION = SPEC["revision"]
MODEL_HASHES = SPEC["hashes"]
NUM_CLASSES = SPEC["classes"]
MODEL_CONFIG = {"model_type": 'beit'}
MODEL_ROOT = Path(__file__).resolve().parent
DATASET_DIR = MODEL_ROOT.parents[3] / "dataset"
SYNSETS_SHA256 = "70002b0ff5de60a3a17a82dbfcff291931f96225ddf941ad2e182fc39e183d15"
EXTENSIONS = {".jpeg", ".jpg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SHANGHAI = timezone(timedelta(hours=8))
for variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"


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

def image_path(root, name):
    relative = Path(name)
    if relative.is_absolute():
        raise ValueError(f"Image name must be relative to --data-root: {name}")
    resolved = (root / relative).resolve()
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
            if "file_name" not in fields or not fields.intersection({"wnid", "class_id"}):
                raise ValueError("Manifest requires file_name and wnid or class_id columns")
            for line, row in enumerate(reader, 2):
                if None in row:
                    raise ValueError(f"Malformed manifest CSV at line {line}")
                name = (row.get("file_name") or "").strip()
                wnid = (row.get("wnid") or "").strip()
                class_id = (row.get("class_id") or "").strip()
                if "wnid" in fields and wnid not in by_synset:
                    raise ValueError(f"Unknown or missing wnid at manifest line {line}: {wnid}")
                if "class_id" in fields and not re.fullmatch(r"[0-9]+", class_id):
                    raise ValueError(f"Invalid model class_id at manifest line {line}: {class_id}")
                target = by_synset[wnid] if wnid else int(class_id)
                if not 0 <= target < 1000:
                    raise ValueError(f"Model class_id outside 0..999 at manifest line {line}")
                if wnid and class_id and target != int(class_id):
                    raise ValueError(f"wnid and class_id disagree at manifest line {line}")
                image_path(root, name)
                samples.append((name, target))
    else:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            relative = path.relative_to(root)
            if len(relative.parts) < 2 or relative.parts[0] not in by_synset:
                raise ValueError(f"Image needs a known wnid directory or a CSV manifest: {relative}")
            image_path(root, relative)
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

class ImageCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, rows):
        indices, images = zip(*rows)
        pixels = self.processor(images=list(images), return_tensors="pt")["pixel_values"]
        return list(indices), pixels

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
        "dataset": dict(dataset),
        "qualification": dataset["qualification"],
        "source": {
            "predictions": {"path": str(raw), "sha256": sha256(raw)},
            "ground_truth": {"kind": "independent_dataset_labels", "path": dataset["manifest"],
                             "sha256": dataset["manifest_sha256"]},
            "model_file_sha256": result["model_file_sha256"],
            "evaluator_source_sha256": result["script_sha256"],
        },
        "native_execution": [dict(result["execution"], settings=result["settings"])],
        "timing": result["timing"],
        "conversion": {"sample_id": "original_relative_image_path", "ranking": "native_saved_order",
                       "class_mapping": "dataset_label_names_and_verified_wordnet_mapping", "dropped_samples": 0},
    }
    bundle = output / "standardized_classification"
    publish(bundle, annotation, predictions, metadata)
    result["scoring_bundle"] = str(bundle)

FOOD_HASHES = {
    "validation-00000-of-00003.parquet":"2815a26a09dc7cb1e587a83065ecb5691a76ae72796f9f49b6e9bd1b471b5f11",
    "validation-00001-of-00003.parquet":"7ca90c6195f711b8884eff2c3035e18e7a18ba1fbb01f8ebdd8b0ee31c64bd8b",
    "validation-00002-of-00003.parquet":"eb53efb57324418771304663cff8b7bbdf149dfd69996a7d15b3a94a04e62999",
}


class EvaluationImages:
    def __init__(self, records):
        self.records = records
        self.cache_key, self.cache_rows = None, None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        from PIL import Image
        _, _, path, group, offset = self.records[index]
        if group is None:
            with Image.open(path) as image:
                return index, image.convert("RGB")
        import pyarrow.parquet as pq
        if self.cache_key != (path, group):
            self.cache_rows = None
            table = pq.ParquetFile(path).read_row_group(group, columns=["image"])
            self.cache_rows = table.column("image").to_pylist()
            self.cache_key = (path, group)
        with Image.open(io.BytesIO(self.cache_rows[offset]["bytes"])) as image:
            return index, image.convert("RGB")


def parse_args():
    parser = argparse.ArgumentParser(description="Full classification evaluation on MUSA")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--model-dir", type=Path, default=MODEL_ROOT / "weights")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.device < 0:
        parser.error("Device must be nonnegative")
    args.batch_size, args.workers, args.warmup = 32, 4, 1
    args.progress_every, args.limit = 20, None
    return args


def prepare_records(output, raw_labels):
    output_labels = {i: raw_labels[k] for i, k in enumerate(sorted(raw_labels))}
    if len(output_labels) != NUM_CLASSES:
        raise ValueError("Model class count differs")
    labels = dict(output_labels)
    records = []
    if SPEC["task"] == "food":
        import pyarrow.parquet as pq
        root = DATASET_DIR / "Food-101"
        for shard, (filename, expected) in enumerate(FOOD_HASHES.items()):
            path = root / filename
            if path.resolve(strict=True) != path or sha256(path) != expected:
                raise ValueError(f"Food-101 source checksum or path differs: {path}")
            parquet = pq.ParquetFile(path)
            names = json.loads(parquet.schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
            if isinstance(names, dict):
                names = [names[str(i)] for i in range(101)]
            if len(names) != 101 or len(set(names)) != 101 or set(names) != set(output_labels.values()):
                raise ValueError("Food-101 class names differ from model labels")
            lookup = {name:i for i,name in output_labels.items()}
            if shard == 0:
                with (output / "class_mapping.csv").open("x", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["dataset_class_id", "class_name", "model_output_row"])
                    writer.writerows((i,name,lookup[name]) for i,name in enumerate(names))
            for group in range(parquet.num_row_groups):
                targets = parquet.read_row_group(group, columns=["label"]).column("label").to_pylist()
                for offset, target in enumerate(targets):
                    records.append((f"validation/{shard}/{group}/{offset}", lookup[names[target]],
                                    str(path), group, offset))
        if Counter(row[1] for row in records) != {i:250 for i in range(101)}:
            raise ValueError("Food-101 requires 250 images per class")
        synsets = [labels[i] for i in range(101)]
        dataset = {
            "id":"Food-101", "name":"Food-101 validation", "split":"validation", "root":str(root),
            "manifest":str(root / "source_files.sha256"),
            "manifest_sha256":sha256(root / "source_files.sha256"),
            "source_file_sha256":FOOD_HASHES, "qualification":"Food-101 full validation",
        }
    else:
        from timm.data.imagenet_info import ImageNetInfo
        root = DATASET_DIR / "imagenet-1k"
        original = load_synsets(root / "imagenet1k_synsets.txt")
        info = ImageNetInfo("imagenet-22k")
        synsets = info.label_names()
        encoded = ("\n".join(synsets) + "\n").encode()
        if hashlib.sha256(encoded).hexdigest() != "0ae24538751973797b29d8dec412b2bdc61bc4ec3ecd081eba0735804236bbd2":
            raise ValueError("timm ImageNet-22K WordNet mapping differs")
        if set(raw_labels) != set(range(21843)) - {9205,15027}:
            raise ValueError("BEiT original label index gaps differ")
        for i in range(21841):
            if info.index_to_description(i).replace("_", " ") != output_labels[i].replace("_", " "):
                raise ValueError(f"BEiT output order differs at row {i}")
        lookup = {name:i for i,name in enumerate(synsets)}
        if set(original) - set(lookup) != {"n04399382"}:
            raise ValueError("Unexpected unmapped ImageNet-1K categories")
        labels[21841] = "teddy, teddy bear (ground truth without a model output)"
        synsets = synsets + ["n04399382"]
        manifest = root / "hf_labels.csv"
        indexed = build_samples(root / "val", original, manifest)
        select_samples(indexed, 50000, None, 42)
        for name, target in indexed:
            records.append((name, lookup.get(original[target], 21841),
                            str(root / "val" / name), None, None))
        if sum(row[1] == 21841 for row in records) != 50:
            raise ValueError("Expected exactly 50 unrepresentable teddy-bear images")
        with (output / "class_mapping.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["imagenet1k_class_id", "wnid", "model_output_row", "scoring_category_id"])
            writer.writerows((i,name,lookup.get(name,""),lookup.get(name,21841))
                             for i,name in enumerate(original))
        (output / "imagenet22k_synsets.txt").write_bytes(encoded)
        dataset = {
            "id":"imagenet-1k", "name":"ImageNet-1K 验证集上的 21,841 类输出评测",
            "split":"validation", "root":str(root / "val"),
            "manifest":str(manifest), "manifest_sha256":sha256(manifest),
            "model_output_classes":21841, "scoring_categories":21842,
            "unrepresentable_images":50, "unrepresentable_label_key":"n04399382",
            "unrepresentable_policy":"count as errors, retain all 50000 images",
            "label_index_repair":"compact original IDs excluding 9205 and 15027, preserving sorted order",
            "qualification":"ImageNet-1K validation, full 21841-class prediction ranking; all 50000 images retained",
        }
    if len(records) != SPEC["count"] or len({row[0] for row in records}) != len(records):
        raise ValueError("Dataset sample count or sample IDs differ")
    return records, labels, output_labels, synsets, dataset


def evaluate(args, result, log, output):
    model_dir = args.model_dir.resolve(strict=True)
    if model_dir != args.model_dir.absolute():
        raise ValueError("Model directory must not depend on symlinks")
    hashes = {name:sha256(model_dir / name) for name in MODEL_HASHES}
    if hashes != MODEL_HASHES or any((model_dir / name).is_symlink() for name in hashes):
        raise ValueError("Model file checksum differs")
    config = json.loads((model_dir / "config.json").read_text())
    validate_model_config(config, MODEL_CONFIG)
    raw_labels = {int(k):v for k,v in config["id2label"].items()}
    records, labels, output_labels, synsets, dataset_info = prepare_records(output, raw_labels)
    samples = [(row[0],row[1]) for row in records]
    image_size = 224
    with (output / "samples.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file_name", "class_id", "label"])
        writer.writerows((name,target,labels[target]) for name,target in samples)
    dataset_info.update(indexed_count=len(samples), selected_count=len(samples), coverage="all_indexed_images")
    result.update(
        model_id=MODEL_ID, verified_model_revision=MODEL_REVISION, model_file_sha256=hashes,
        model_dir=str(model_dir), script_sha256=sha256(__file__), dataset=dataset_info,
        preprocessing={"source":"local official preprocessor_config.json", "input_shape":[3,224,224],
                       "rgb":True, "random_augmentation":False})
    (output / "classification_source.py").write_bytes(
        (MODEL_ROOT / "inference/classification.py").read_bytes())
    log(f"Verified {len(samples)} images; model outputs={NUM_CLASSES}; scoring categories={len(labels)}")

    sys.path.insert(0, str(MODEL_ROOT / "inference"))
    from classification import publish

    import numpy as np
    import PIL
    import torch
    import torch_musa
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    import transformers
    from torch.utils.data import DataLoader
    from transformers import AutoImageProcessor, AutoModelForImageClassification, AutoConfig

    if not torch.musa.is_available() or args.device >= torch.musa.device_count():
        raise RuntimeError(f"MUSA device {args.device} is unavailable")
    torch.musa.set_device(args.device)
    device = torch.device(f"musa:{args.device}")
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False
    processor = AutoImageProcessor.from_pretrained(str(model_dir), local_files_only=True, use_fast=False)
    result["preprocessing"]["processor_configuration"] = processor.to_dict()
    runtime_config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    runtime_config.id2label = output_labels
    runtime_config.label2id = {v:k for k,v in output_labels.items()}
    runtime_config.to_json_file(str(output / "runtime_config.json"))
    model, loading = AutoModelForImageClassification.from_pretrained(
        str(model_dir), config=runtime_config, local_files_only=True, use_safetensors=False,
        attn_implementation="eager", output_loading_info=True
    )
    if any(loading.get(key) for key in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")):
        raise ValueError(f"Checkpoint loading mismatch: {loading}")
    model = model.eval().to(device=device, dtype=torch.float32)
    validate_model_config(model.config.to_dict(), MODEL_CONFIG)
    if model.training or {p.dtype for p in model.parameters()} != {torch.float32}:
        raise RuntimeError("Actual model must use eval mode and FP32 parameters")
    if {parameter.device for parameter in model.parameters()} != {device}:
        raise RuntimeError("Model parameters are not all on the selected MUSA device")
    dataset = EvaluationImages(records)
    collator = ImageCollator(processor)
    loader_options = {"multiprocessing_context": "spawn"} if args.workers else {}
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                        collate_fn=collator, drop_last=False, pin_memory=False,
                        worker_init_fn=functools.partial(init_worker_threads, output_dir=str(output)), **loader_options)
    result.update({
        "execution": {"hostname": socket.gethostname(), "pid": os.getpid(),
                      "python_executable": sys.executable, "backend": "musa",
                      "model_parameter_device": str(next(model.parameters()).device),
                      "model_parameter_dtype": str(next(model.parameters()).dtype)},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "torch": torch.__version__, "torch_musa": torch_musa.__version__,
                        "transformers": transformers.__version__, "numpy": np.__version__, "pillow": PIL.__version__},
        "gpu": {"name": torch.musa.get_device_name(args.device), "device": str(device), "visible_count": torch.musa.device_count()},
        "settings": {"dtype": "float32", "execution_mode": "eager", "batch_size": args.batch_size,
                     "workers": args.workers, "warmup_batches": args.warmup, "amp_enabled": False,
                     "matmul_allow_tf32": bool(torch.backends.musa.matmul.allow_tf32),
                     "mudnn_allow_tf32": bool(torch.backends.mudnn.allow_tf32),
                     "cpu_threads": torch.get_num_threads(),
                     "cpu_interop_threads": torch.get_num_interop_threads()},
        "metrics": {"top1": "Highest-scoring class equals the canonical target ID",
                    "top5": "Canonical target ID is present among the five highest-scoring classes",
                    "ranking": "Descending logits; exact ties choose lower canonical class ID first"},
        "prediction_schema_version": 2,
    })
    log(f"Host: {socket.gethostname()}; PID: {os.getpid()}; Python: {sys.executable}")
    log(f"GPU: {result['gpu']['name']} ({device}); FP32, eager, batch size {args.batch_size}")
    with torch.inference_mode():
        if args.limit is not None:
            names, pixels = collator([dataset[0]])
            logits = model(pixel_values=pixels.to(device=device, dtype=torch.float32)).logits
            torch.musa.synchronize()
            if (logits.shape != (1, NUM_CLASSES) or logits.device != device or logits.dtype != torch.float32
                    or not torch.isfinite(logits).all().item()):
                raise RuntimeError("Single-image probe returned invalid logits")
            result["single_image_check"] = {
                "file_name": samples[names[0]][0], "top1_id": int(logits.argmax(dim=-1).item()),
            }
        if args.warmup:
            _, warm_pixels = collator([dataset[i] for i in range(min(args.batch_size, len(dataset)))])
            warm_pixels = warm_pixels.to(device=device, dtype=torch.float32)
            for _ in range(args.warmup):
                model(pixel_values=warm_pixels)
            torch.musa.synchronize()
            del warm_pixels
        forward_seconds = 0.0
        batches = 0
        started = time.perf_counter()
        fields = ["file_name", "target_id", "target_label_key", "target_label", "predicted_id",
                  "predicted_label_key", "predicted_label", "score", "correct",
                  "top5_ids", "top5_label_keys", "top5_labels", "top5_scores", "top5_correct"]
        with (output / "predictions.csv").open("x", encoding="utf-8", newline="") as stream:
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
                if logits.device != device or logits.dtype != torch.float32 or tuple(logits.shape) != (len(indices), NUM_CLASSES):
                    raise RuntimeError(f"Unexpected output device or shape: {logits.device}, {tuple(logits.shape)}")
                if batches == 0:
                    result["execution"].update(input_device=str(pixels.device), output_device=str(logits.device),
                                               first_input_shape=list(pixels.shape), first_output_shape=list(logits.shape))
                cpu_logits = logits.float().cpu()
                if not torch.isfinite(cpu_logits).all().item():
                    raise RuntimeError(f"Nonfinite logits for images {[samples[i][0] for i in indices]}")
                ranked_ids, ranked_scores = top5_predictions(cpu_logits)
                for index, top_ids, top_scores in zip(indices, ranked_ids, ranked_scores):
                    name, target = samples[index]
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
            "forward_scope": "Wall time per model forward with MUSA synchronization immediately before the timer and after the forward; excludes input transfer, decode, preprocessing, postprocessing and result writes.",
        },
    })
    publish_score_bundle(output, result, samples, labels, publish)
    (output / "inference_output.json").write_text(json.dumps(
        {'state': 'completed', 'task': 'classification', 'bundles': ['standardized_classification']}, indent=2) + "\n", encoding="utf-8")
    log(f"Completed: Top-1={result['top1_accuracy_percent']:.4f}%; Top-5={result['top5_accuracy_percent']:.4f}%; mean_forward={result['timing']['forward_ms_per_image']:.4f} ms/image")

def main():
    args = parse_args()
    output = args.output_dir or MODEL_ROOT / "result" / datetime.now(SHANGHAI).strftime("eval_s5000_%Y%m%d_%H%M%S_%f")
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
