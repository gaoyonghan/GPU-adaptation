#!/usr/bin/env python3
"""Run pinned face classifier on S5000 and publish a project classification scoring bundle."""

import argparse
import io
import pickle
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

SPEC = {'folder': 'dima806_fairface_age_image_detection', 'model': 'dima806/fairface_age_image_detection', 'revision': '4e02ab8057ea7fd74b1670940995c5dfda3e6ec0', 'dataset': 'FairFace', 'split': 'validation', 'count': 10954, 'source': 'val.pt', 'labels': ['0-2', '3-9', '10-19', '20-29', '30-39', '40-49', '50-59', '60-69', 'more than 70'], 'hashes': {'config.json': '1ce878a77395b4a6a4da291a09b2b627d7d9b31bbe3be1fb1a37ad4d63f1a7e2', 'preprocessor_config.json': '445c77049d082004aa07593344d5e1f521f1198228bf586196f70ce7ae021414', 'model.safetensors': '1265d8e5a8a363a615898be873c224aebc6f310654bf23b1745da0975a7b7555'}}
MODEL_ID = SPEC["model"]
MODEL_REVISION = SPEC["revision"]
MODEL_HASHES = SPEC["hashes"]
MODEL_CONFIG = {"model_type":"vit"}
NUM_CLASSES = len(SPEC["labels"])
MODEL_ROOT = Path(__file__).resolve().parent
DATASET_DIR = MODEL_ROOT.parents[3] / "dataset" / SPEC["dataset"]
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


class PlainDataUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError(f"Unexpected data object: {module}.{name}")


def load_records(source):
    records = []
    if SPEC["dataset"] == "FairFace":
        if sha256(source) != "84872ed6677728e503cef760ae012a49a7c643144313fce2d03fe660a0ebc437":
            raise ValueError("FairFace validation checksum differs")
        with source.open("rb") as stream:
            rows = PlainDataUnpickler(stream).load()
        for row in rows:
            target = SPEC["labels"].index(row["age"])
            payload = row["img_bytes"]
            if not isinstance(payload, bytes) or not payload:
                raise ValueError("Invalid FairFace image bytes")
            records.append((str(row["_id"]), target, payload))
    else:
        if hashlib.md5(source.read_bytes()).hexdigest() != "f8428a1edbd21e88f42c73edd2a14f95":
            raise ValueError("FER2013 CSV differs from the original dataset")
        names = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
        counts = Counter()
        with source.open(encoding="utf-8", newline="") as stream:
            for index, row in enumerate(csv.DictReader(stream)):
                counts[row["Usage"]] += 1
                target_id = int(row["emotion"])
                if not 0 <= target_id < len(names):
                    raise ValueError("Invalid FER2013 emotion ID")
                if row["Usage"] == SPEC["split"]:
                    payload = bytes(map(int, row["pixels"].split()))
                    if len(payload) != 2304:
                        raise ValueError("FER2013 image must contain 48x48 pixels")
                    records.append((f"PrivateTest/row_{index:05d}", SPEC["labels"].index(names[target_id]), payload))
        if counts != {"Training":28709, "PublicTest":3589, "PrivateTest":3589}:
            raise ValueError(f"FER2013 split counts differ: {counts}")
    if len(records) != SPEC["count"] or len({r[0] for r in records}) != len(records):
        raise ValueError("Dataset count or unique sample IDs differ")
    return records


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
    def __init__(self, payloads):
        self.payloads = payloads

    def __len__(self):
        return len(self.payloads)

    def __getitem__(self, index):
        from PIL import Image
        payload = self.payloads[index]
        if SPEC["dataset"] == "FairFace":
            with Image.open(io.BytesIO(payload)) as image:
                rgb = image.convert("RGB")
        else:
            rgb = Image.frombytes("L", (48, 48), payload).convert("RGB")
        return index, rgb


class ImageCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, rows):
        indices, images = zip(*rows)
        pixels = self.processor(images=list(images), return_tensors="pt")["pixel_values"]
        return list(indices), pixels


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-source", type=Path, default=DATASET_DIR / SPEC["source"])
    parser.add_argument("--model-dir", type=Path, default=MODEL_ROOT / "weights")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if (args.batch_size, args.workers, args.warmup) != (32, 4, 1):
        parser.error("Fixed settings: batch 32, workers 4, warmup 1")
    if args.device < 0 or args.progress_every < 1 or (args.limit is not None and not 1 <= args.limit <= SPEC["count"]):
        parser.error("Invalid device, progress interval or limit")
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
                raise ValueError(f"Prediction and selected dataset label disagree: {sample_id}")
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
        "qualification": (SPEC["dataset"] + " full " + SPEC["split"] if dataset["coverage"] == "all_indexed_images"
                          else SPEC["dataset"] + " smoke subset"),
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
                       "class_mapping": "dataset_label_names_to_model_ids", "dropped_samples": 0},
    }
    bundle = output / "standardized_classification"
    publish(bundle, annotation, predictions, metadata)
    result["scoring_bundle"] = str(bundle)


def evaluate(args, result, log, output):
    source = args.data_source.resolve(strict=True)
    model_dir = args.model_dir.resolve(strict=True)
    if source != args.data_source.absolute() or model_dir != args.model_dir.absolute():
        raise ValueError("Dataset and weights paths must not depend on symlinks")
    image_size = 224
    lines = (model_dir / "model_files.sha256").read_text().splitlines()
    if f"# Revision: {MODEL_REVISION}" not in lines:
        raise ValueError("Weight manifest revision differs")
    declared = dict((line.split()[1], line.split()[0]) for line in lines if line and not line.startswith("#"))
    hashes = {name: sha256(model_dir / name) for name in MODEL_HASHES}
    if declared != MODEL_HASHES or hashes != MODEL_HASHES:
        raise ValueError("Weight hashes differ from pinned upstream files")
    config = json.loads((model_dir / "config.json").read_text())
    validate_model_config(config, MODEL_CONFIG)
    labels = {int(key): value for key, value in config["id2label"].items()}
    if labels != dict(enumerate(SPEC["labels"])):
        raise ValueError("Model class order differs from verified labels")
    synsets = SPEC["labels"]
    records = load_records(source)
    if args.limit is not None:
        indices = sorted(random.Random(args.seed).sample(range(len(records)), args.limit))
        records = [records[i] for i in indices]
    samples = [(name, target) for name, target, _ in records]
    payloads = [payload for _, _, payload in records]
    index_hash = hashlib.sha256()
    for name, target, payload in records:
        index_hash.update(json.dumps([name, target, hashlib.sha256(payload).hexdigest()]).encode() + b"\n")
    result.update({
        "model_id":MODEL_ID, "verified_model_revision":MODEL_REVISION,
        "model_dir":str(model_dir), "model_file_sha256":hashes, "script_sha256":sha256(__file__),
        "dataset":{
            "id":SPEC["dataset"], "name":SPEC["dataset"] + " " + SPEC["split"], "split":SPEC["split"],
            "root":str(source.parent), "manifest":str(source), "manifest_sha256":sha256(source),
            "indexed_count":SPEC["count"], "selected_count":len(samples), "index_sha256":index_hash.hexdigest(),
            "coverage":"all_indexed_images" if args.limit is None else "random_subset",
            "class_mapping":"dataset label names to pinned model IDs", "indexed_class_count":len(labels),
            "limitations":["Training/evaluation overlap of the released model has not been independently audited."]},
        "preprocessing":{"source":"local official preprocessor_config.json", "input_shape":[3,224,224],
                         "rgb":True, "random_augmentation":False},
    })
    with (output / "samples.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file_name", "class_id", "label"])
        writer.writerows((name, target, labels[target]) for name, target in samples)
    helper = MODEL_ROOT / "inference/classification.py"
    (output / "classification_source.py").write_bytes(helper.read_bytes())
    log(f"Verified {len(samples)}/{SPEC['count']} images, dataset labels and model hashes.")
    if args.validate_only:
        result["status"] = "validated_only_no_inference"
        return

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
        if dataset:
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
                warm_logits = model(pixel_values=warm_pixels).logits
            torch.musa.synchronize()
            if (warm_logits.shape != (len(warm_pixels), NUM_CLASSES)
                    or warm_logits.device != device or warm_logits.dtype != torch.float32
                    or not torch.isfinite(warm_logits).all().item()):
                raise RuntimeError("Untimed batch check returned invalid logits")
            del warm_logits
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
