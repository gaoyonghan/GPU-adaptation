#!/usr/bin/env python3
"""Run pinned trpakov ViT facial-expression classifier on S5000 and publish a project classification scoring bundle."""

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

SPEC = {'model': 'trpakov/vit-face-expression', 'revision': 'ef0bc6fc34241b6587e7e009e7711357be28c024', 'dataset': 'FER2013', 'split': 'PrivateTest', 'count': 3589, 'source': 'fer2013.csv', 'labels': ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise'], 'hashes': {'config.json': '41a4c8a0f7408831d2d815e1ca99d4613ce81047532b2b421ea7c47f401e4b60', 'preprocessor_config.json': 'af4eb4d79cf61b47010fc0bc9352ee967579c417423b4917188d809b7e048948', 'model.safetensors': '48acf03b1fd90ea45c5e91eb3be2f364cee1c1342639962bd4eae1eac2ad2f93'}}
MODEL_ID = SPEC["model"]
MODEL_REVISION = SPEC["revision"]
MODEL_HASHES = SPEC["hashes"]
MODEL_CONFIG = {"model_type":"vit", "image_size":224}
NUM_CLASSES = 7
MODEL_ROOT = Path(__file__).resolve().parent
DATASET_DIR = MODEL_ROOT.parents[3] / "dataset/FER2013"
SHANGHAI = timezone(timedelta(hours=8))
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"


def now():
    return datetime.now(SHANGHAI).isoformat()

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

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
                raise ValueError(f"Prediction and selected FER2013 label disagree: {sample_id}")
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
        "qualification": ("FER2013 full PrivateTest" if dataset["coverage"] == "all_indexed_images"
                          else "FER2013 PrivateTest subset"),
        "source": {
            "predictions": {"path": str(raw), "sha256": sha256(raw)},
            "ground_truth": {"kind": "original_fer2013_labels", "path": dataset["manifest"],
                             "sha256": dataset["manifest_sha256"]},
            "model_file_sha256": result["model_file_sha256"],
            "evaluator_source_sha256": result["script_sha256"],
        },
        "native_execution": [dict(result["execution"], settings=result["settings"])],
        "timing": result["timing"],
        "conversion": {"sample_id": "original_relative_image_path", "ranking": "native_saved_order",
                       "class_mapping": "fer2013_label_names_to_model_ids", "dropped_samples": 0},
    }
    bundle = output / "standardized_classification"
    publish(bundle, annotation, predictions, metadata)
    result["scoring_bundle"] = str(bundle)

def parse_args():
    parser = argparse.ArgumentParser(description="FER2013 full PrivateTest on MUSA")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--data-source", type=Path, default=DATASET_DIR / "fer2013.csv")
    parser.add_argument("--model-dir", type=Path, default=MODEL_ROOT / "weights")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.device < 0 or (args.limit is not None and not 1 <= args.limit <= 3589):
        parser.error("Invalid device or sample limit")
    args.batch_size, args.workers, args.warmup = 32, 4, 1
    args.seed, args.progress_every, args.validate_only = 42, 10, False
    return args


class ImageDataset:
    def __init__(self, payloads):
        self.payloads = payloads

    def __len__(self):
        return len(self.payloads)

    def __getitem__(self, index):
        from PIL import Image
        return index, Image.frombytes("L", (48, 48), self.payloads[index]).convert("RGB")


def evaluate(args, result, log, output):
    source = args.data_source.absolute()
    model_dir = args.model_dir.absolute()
    image_size = 224
    if source.resolve(strict=True) != source or model_dir.resolve(strict=True) != model_dir:
        raise ValueError("Dataset and weight paths must not depend on symlinks")
    hashes = {name: sha256(model_dir / name) for name in MODEL_HASHES}
    if hashes != MODEL_HASHES or any((model_dir / name).is_symlink() for name in hashes):
        raise ValueError("Model weights or configuration checksums differ")
    config = json.loads((model_dir / "config.json").read_text())
    validate_model_config(config, MODEL_CONFIG)
    labels = {int(k): v for k, v in config["id2label"].items()}
    if labels != dict(enumerate(SPEC["labels"])):
        raise ValueError("Model class order differs")
    if hashlib.md5(source.read_bytes()).hexdigest() != "f8428a1edbd21e88f42c73edd2a14f95":
        raise ValueError("FER2013 CSV differs from the original dataset")
    original_labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
    records, counts = [], Counter()
    with source.open(encoding="utf-8", newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            counts[row["Usage"]] += 1
            original_id = int(row["emotion"])
            if not 0 <= original_id <= 6:
                raise ValueError("Invalid FER2013 label")
            if row["Usage"] == "PrivateTest":
                payload = bytes(map(int, row["pixels"].split()))
                if len(payload) != 2304:
                    raise ValueError("Invalid 48x48 image")
                target = SPEC["labels"].index(original_labels[original_id])
                records.append((f"PrivateTest/row_{index:05d}", target, payload))
    if counts != {"Training":28709, "PublicTest":3589, "PrivateTest":3589}:
        raise ValueError(f"FER2013 split counts differ: {counts}")
    if args.limit is not None:
        indices = sorted(random.Random(args.seed).sample(range(len(records)), args.limit))
        records = [records[i] for i in indices]
    samples = [(name, target) for name, target, _ in records]
    payloads = [payload for _, _, payload in records]
    synsets = SPEC["labels"]
    with (output / "samples.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file_name", "class_id", "label", "image_sha256"])
        writer.writerows((name, target, labels[target], hashlib.sha256(payload).hexdigest())
                         for name, target, payload in records)
    result.update({
        "model_id": MODEL_ID, "verified_model_revision": MODEL_REVISION,
        "model_dir": str(model_dir), "model_file_sha256": hashes, "script_sha256": sha256(__file__),
        "dataset": {
            "id":"FER2013", "name":"FER2013 PrivateTest", "split":"PrivateTest",
            "root":str(source.parent), "manifest":str(source), "manifest_sha256":sha256(source),
            "indexed_count":3589, "selected_count":len(samples), "indexed_class_count":7,
            "coverage":"all_indexed_images" if args.limit is None else "random_subset",
        },
        "preprocessing": {
            "source":"local official preprocessor_config.json", "input_shape":[3,224,224],
            "rgb":True, "random_augmentation":False,
        },
    })
    (output / "classification_source.py").write_bytes(
        (MODEL_ROOT / "inference/classification.py").read_bytes())
    log(f"Verified FER2013 PrivateTest: {len(samples)}/3589 images; class mapping checked")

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
    from transformers import AutoImageProcessor, ViTForImageClassification

    if not torch.musa.is_available() or args.device >= torch.musa.device_count():
        raise RuntimeError(f"MUSA device {args.device} is unavailable")
    torch.musa.set_device(args.device)
    device = torch.device(f"musa:{args.device}")
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False
    processor = AutoImageProcessor.from_pretrained(str(model_dir), local_files_only=True, use_fast=False)
    result["preprocessing"]["processor_configuration"] = processor.to_dict()
    model = ViTForImageClassification.from_pretrained(
        str(model_dir), local_files_only=True, use_safetensors=True, attn_implementation="eager"
    ).eval().to(device=device, dtype=torch.float32)
    validate_model_config(model.config.to_dict(), MODEL_CONFIG)
    if model.training or {p.dtype for p in model.parameters()} != {torch.float32}:
        raise RuntimeError("Actual model must use eval mode and FP32 parameters")
    if {parameter.device for parameter in model.parameters()} != {device}:
        raise RuntimeError("Model parameters are not all on the selected MUSA device")
    dataset = ImageDataset(payloads)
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
