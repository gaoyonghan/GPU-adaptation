#!/usr/bin/env python3
"""Run pinned BEiT full-output classifier on A100 and publish a project classification scoring bundle."""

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
MANIFEST_SHA = 'f7736117da2825dc0c721dcd41b28d8ea0dccd045acf7b9eb85c0c510748d0b5'
SAMPLE_SHA = 'd784ef9407b9cc0c7a7001ea808879ab9bd240295c96959e98f666e756400ac8'
MAPPING_SHA = '2346ee0dc6fdd61c6d569bb9f6b4779d86664a5f7038e556b4683fe0d4a1a700'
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

class EvaluationImages:
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        from PIL import Image

        name, _, path, expected = self.records[index]
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
            payload = stream.read()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Image SHA-256 mismatch: {name}")
        with Image.open(io.BytesIO(payload)) as image:
            return index, image.convert("RGB")


def parse_args():
    parser = argparse.ArgumentParser(description="Full classification evaluation on CUDA")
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
    val = root / "val"
    if not val.is_dir() or val.resolve(strict=True) != val:
        raise ValueError("ImageNet validation directory is missing or uses a symlink")
    if any(path.resolve(strict=True) != path for path in (manifest, root / "imagenet1k_synsets.txt")):
        raise ValueError("ImageNet metadata paths must not depend on symlinks")
    indexed, expected_sha = build_samples(val, original, manifest)
    select_samples(indexed, 50000, None, 42)
    for name, target in indexed:
        records.append((name, lookup.get(original[target], 21841),
                        str(val / name), expected_sha[name]))
    if sum(row[1] == 21841 for row in records) != 50:
        raise ValueError("Expected exactly 50 unrepresentable teddy-bear images")
    with (output / "class_mapping.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["imagenet1k_class_id", "wnid", "model_output_row", "scoring_category_id"])
        writer.writerows((i,name,lookup.get(name,""),lookup.get(name,21841))
                         for i,name in enumerate(original))
    if sha256(output / "class_mapping.csv") != MAPPING_SHA:
        raise ValueError("BEiT class mapping differs from S5000")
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
    log("Checking model weights and config SHA-256.")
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
    if sha256(output / "samples.csv") != SAMPLE_SHA:
        raise ValueError("BEiT sample order or mapped labels differ from S5000")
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
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    import transformers
    from torch.utils.data import DataLoader
    from transformers import AutoImageProcessor, AutoModelForImageClassification, AutoConfig

    if not torch.cuda.is_available() or args.device >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {args.device} is unavailable")
    torch.cuda.set_device(args.device)
    device = torch.device(f"cuda:{args.device}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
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
        raise RuntimeError("Model parameters are not all on the selected CUDA device")
    dataset = EvaluationImages(records)
    collator = ImageCollator(processor)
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
                        "transformers": transformers.__version__, "numpy": np.__version__, "pillow": PIL.__version__},
        "gpu": {"name": torch.cuda.get_device_name(args.device), "device": str(device), "visible_count": torch.cuda.device_count()},
        "settings": {"dtype": "float32", "execution_mode": "eager", "batch_size": args.batch_size,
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
    log(f"GPU: {result['gpu']['name']} ({device}); FP32, eager, batch size {args.batch_size}")
    with torch.inference_mode():
        if args.limit is not None:
            names, pixels = collator([dataset[0]])
            logits = model(pixel_values=pixels.to(device=device, dtype=torch.float32)).logits
            torch.cuda.synchronize()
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
            torch.cuda.synchronize()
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
                torch.cuda.synchronize()
                forward_start = time.perf_counter()
                logits = model(pixel_values=pixels).logits
                torch.cuda.synchronize()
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
                    if index != result["evaluated_count"]:
                        raise ValueError("DataLoader sample order differs from the manifest")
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
            "forward_scope": "Wall time per model forward with CUDA synchronization immediately before the timer and after the forward; excludes input transfer, decode, preprocessing, postprocessing and result writes.",
        },
    })
    result["dataset"]["verified_image_sha256_count"] = count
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
