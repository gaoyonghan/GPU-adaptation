#!/usr/bin/env python3
"""Evaluate microsoft/colipri on the paper's CT-RATE zero-shot route.

Volumes are downloaded one at a time and deleted immediately after inference.
Each prediction is committed atomically so an interrupted run resumes safely.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import platform
import random
import shutil
import sys
import time
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PREFLIGHT_PATH = ROOT / "evaluation_audit/colipri_ctrate_official_preflight.json"
LABELS_PATH = Path("/tmp/ctrate_preflight/dataset/multi_abnormality_labels/valid_predicted_labels.csv")
MODEL_PATH = ROOT / "models/microsoft/colipri/model.safetensors"
TEXT_MODEL_PATH = Path(__file__).resolve().parents[2] / "weights" / "BiomedVLP-CXR-BERT-specialized"
RESULT_ROOT = ROOT / "results/official/colipri_ctrate_zero_shot"
STREAM_ROOT = Path("/tmp/colipri_ctrate_stream")
DATASET_REPO = "ibrahimhamamci/CT-RATE"
DATASET_REVISION = "deeca4d89e9f978d4d1bccd88a55071ddbb146bb"
MODEL_REVISION = "be872ebec5c62894cf183b09835ec6fd7be537f5"
SEED = 20260909
INPUT_SIZE = 160
SPACING_MM = 2
TEMPERATURE = 0.07
REFERENCE = {
    "macro_auprc_percent": 49.39,
    "macro_auroc_percent": 79.81,
    "macro_auprc_95ci_percent": [48.3, 51.3],
    "macro_auroc_95ci_percent": [79.2, 80.7],
}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_targets(labels: list[str]) -> dict[str, list[int]]:
    with LABELS_PATH.open(newline="", encoding="utf-8-sig") as source:
        rows = csv.DictReader(source)
        return {
            row["VolumeName"]: [int(row[label]) for label in labels]
            for row in rows
        }


def remove_streamed_volume(path: Path) -> None:
    if path.is_file():
        path.unlink()
    current = path.parent
    stop = STREAM_ROOT.resolve()
    while current != stop and stop in current.resolve().parents:
        try:
            current.rmdir()
        except OSError:
            break
        current = current.parent


def free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


def download_volume(record: dict[str, Any]) -> Path:
    from huggingface_hub import hf_hub_download

    volume_name = record["provisional_lowest_reconstruction_id"]
    remote_bytes = int(record["remote_bytes"])
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            local_path = Path(hf_hub_download(
                repo_id=DATASET_REPO,
                filename=record["provisional_repo_path"],
                repo_type="dataset",
                revision=DATASET_REVISION,
                token=True,
                local_dir=STREAM_ROOT,
            ))
            if local_path.stat().st_size != remote_bytes:
                remove_streamed_volume(local_path)
                raise RuntimeError(f"Downloaded size mismatch for {volume_name}")
            return local_path
        except Exception as error:
            last_error = error
            print(
                f"download {volume_name} attempt {attempt}/3 failed: {error}",
                flush=True,
            )
            if attempt < 3:
                time.sleep(5 * attempt)
    raise RuntimeError(f"Failed to download {volume_name}") from last_error


def print_mapping(preflight: dict[str, Any]) -> None:
    mapping = preflight["official_mapping"]
    print("COLIPRI OFFICIAL EVALUATION PREFLIGHT", flush=True)
    print(
        f"checkpoint: {mapping['checkpoint']['model_id']}@{mapping['checkpoint']['revision']}",
        flush=True,
    )
    print(
        f"dataset: {mapping['dataset']['repo_id']}@{mapping['dataset']['revision']} "
        f"split={mapping['dataset']['split']}",
        flush=True,
    )
    print(
        "protocol: 16-label short-prompt zero-shot; 160^3 centre crop at 2 mm; "
        "cosine/0.07 two-way softmax",
        flush=True,
    )
    print(
        f"reference: macro AUPRC={REFERENCE['macro_auprc_percent']}%, "
        f"macro AUROC={REFERENCE['macro_auroc_percent']}%",
        flush=True,
    )
    print(
        f"manifest: {preflight['manifest_summary']['acquisitions_after_head_exclusion']} volumes, "
        f"{preflight['manifest_summary']['required_validation_gib']} GiB streamed",
        flush=True,
    )
    if preflight.get("hard_missing_items"):
        raise RuntimeError(f"Preflight has hard missing items: {preflight['hard_missing_items']}")
    if preflight.get("preflight_decision") != "pass":
        raise RuntimeError(f"Preflight decision is not pass: {preflight.get('preflight_decision')}")
    print("preflight: PASS", flush=True)


def completed_predictions(records: list[dict[str, Any]], prediction_dir: Path) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records):
        path = prediction_dir / f"{index:04d}.json"
        if not path.is_file():
            continue
        try:
            prediction = read_json(path)
        except (json.JSONDecodeError, OSError):
            continue
        if (
            prediction.get("index") == index
            and prediction.get("volume_name") == record["provisional_lowest_reconstruction_id"]
            and len(prediction.get("positive_probabilities", [])) == 16
            and len(prediction.get("targets", [])) == 16
        ):
            completed[prediction["volume_name"]] = prediction
    return completed


def calculate_metrics(predictions: list[dict[str, Any]], labels: list[str]) -> dict[str, Any]:
    import numpy as np
    from sklearn.metrics import average_precision_score
    from sklearn.metrics import roc_auc_score

    targets = np.asarray([prediction["targets"] for prediction in predictions], dtype=np.int64)
    scores = np.asarray(
        [prediction["positive_probabilities"] for prediction in predictions],
        dtype=np.float64,
    )

    def score_rows(indices: Any) -> tuple[list[float], list[float]]:
        selected_targets = targets[indices]
        selected_scores = scores[indices]
        auprc = [
            float(average_precision_score(selected_targets[:, column], selected_scores[:, column]))
            for column in range(len(labels))
        ]
        auroc = [
            float(roc_auc_score(selected_targets[:, column], selected_scores[:, column]))
            for column in range(len(labels))
        ]
        return auprc, auroc

    point_auprc, point_auroc = score_rows(np.arange(len(predictions)))
    rng = np.random.default_rng(SEED)
    bootstrap_auprc: list[float] = []
    bootstrap_auroc: list[float] = []
    for _ in range(100):
        indices = rng.integers(0, len(predictions), size=len(predictions))
        sample_auprc, sample_auroc = score_rows(indices)
        bootstrap_auprc.append(float(np.mean(sample_auprc)))
        bootstrap_auroc.append(float(np.mean(sample_auroc)))

    point_macro_auprc = 100 * float(np.mean(point_auprc))
    point_macro_auroc = 100 * float(np.mean(point_auroc))
    result = {
        "sample_count": len(predictions),
        "label_count": len(labels),
        "per_label": {
            label: {
                "positives": int(targets[:, index].sum()),
                "prevalence_percent": round(100 * float(targets[:, index].mean()), 6),
                "auprc_percent": round(100 * point_auprc[index], 6),
                "auroc_percent": round(100 * point_auroc[index], 6),
            }
            for index, label in enumerate(labels)
        },
        "point_estimate": {
            "macro_auprc_percent": round(point_macro_auprc, 6),
            "macro_auroc_percent": round(point_macro_auroc, 6),
        },
        "bootstrap_100_seed_20260909": {
            "macro_auprc_mean_percent": round(100 * float(np.mean(bootstrap_auprc)), 6),
            "macro_auprc_95ci_percent": [
                round(100 * float(value), 6)
                for value in np.percentile(bootstrap_auprc, [2.5, 97.5])
            ],
            "macro_auroc_mean_percent": round(100 * float(np.mean(bootstrap_auroc)), 6),
            "macro_auroc_95ci_percent": [
                round(100 * float(value), 6)
                for value in np.percentile(bootstrap_auroc, [2.5, 97.5])
            ],
        },
        "official_reference": REFERENCE,
        "reference_interval_check": {
            "point_auprc_within_published_95ci": (
                REFERENCE["macro_auprc_95ci_percent"][0]
                <= point_macro_auprc
                <= REFERENCE["macro_auprc_95ci_percent"][1]
            ),
            "point_auroc_within_published_95ci": (
                REFERENCE["macro_auroc_95ci_percent"][0]
                <= point_macro_auroc
                <= REFERENCE["macro_auroc_95ci_percent"][1]
            ),
        },
    }
    return result


def main() -> None:
    global STREAM_ROOT

    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--prefetch", type=int, default=4)
    parser.add_argument("--stream-root", type=Path, default=STREAM_ROOT)
    args = parser.parse_args()

    STREAM_ROOT = args.stream_root.resolve()
    STREAM_ROOT.mkdir(parents=True, exist_ok=True)
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    prediction_dir = RESULT_ROOT / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)

    lock_handle = (RESULT_ROOT / "run.lock").open("w")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError("Another COLIPRI CT-RATE evaluator is already running") from error

    preflight = read_json(PREFLIGHT_PATH)
    print_mapping(preflight)
    if args.preflight_only:
        return
    if not LABELS_PATH.is_file() or not TEXT_MODEL_PATH.is_dir():
        raise FileNotFoundError("Official labels or pinned CXR-BERT dependency are missing")

    records = preflight["provisional_manifest"]
    labels = preflight["official_mapping"]["protocol"]["labels"]
    targets_by_volume = load_targets(labels)
    completed = completed_predictions(records, prediction_dir)
    remaining = [
        (index, record)
        for index, record in enumerate(records)
        if record["provisional_lowest_reconstruction_id"] not in completed
    ]
    if args.prefetch < 1 or args.prefetch > 8:
        raise ValueError("--prefetch must be between 1 and 8")

    progress_path = RESULT_ROOT / "progress.json"
    progress = {
        "status": "starting",
        "started_or_resumed_at": now(),
        "model_id": "microsoft/colipri",
        "model_revision": MODEL_REVISION,
        "dataset_revision": DATASET_REVISION,
        "total_samples": len(records),
        "already_completed": len(completed),
        "scheduled_this_process": len(remaining),
        "download_prefetch_workers": args.prefetch,
        "stream_root": str(STREAM_ROOT),
    }
    atomic_json(progress_path, progress)

    random.seed(SEED)
    os.environ.setdefault("PYTHONHASHSEED", str(SEED))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_XET_CACHE", str(STREAM_ROOT / ".xet"))
    os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
    os.environ.setdefault("HF_XET_SHARD_CACHE_SIZE_LIMIT", "268435456")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

    import numpy as np
    import torch
    from colipri import get_model
    from colipri import get_processor
    from safetensors.torch import load_file

    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    print("loading pinned COLIPRI-CRM checkpoint", flush=True)
    model = get_model(
        pretrained=False,
        input_size=INPUT_SIZE,
        **{
            "model.text_encoder.backbone.pretrained_model_name_or_path": str(TEXT_MODEL_PATH),
            "model.text_encoder.backbone.local_files_only": True,
        },
    )
    incompatible = model.load_state_dict(load_file(MODEL_PATH), strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Checkpoint keys mismatch: {incompatible}")
    model = model.eval().cuda()
    processor = get_processor(
        input_size=INPUT_SIZE,
        spacing=SPACING_MM,
        **{
            "processor.tokenizer.pretrained_model_name_or_path": str(TEXT_MODEL_PATH),
            "processor.tokenizer.local_files_only": True,
        },
    )

    prompts: list[str] = []
    for label in labels:
        abnormality = label.casefold()
        prompts.extend([f"{abnormality} present", f"no {abnormality} present"])
    token_ids, attention_mask = processor.process_text(prompts)
    with torch.inference_mode():
        text_features = model.encode_text(
            token_ids.cuda(), attention_mask.cuda(), pool=True, normalize=True,
        ).reshape(len(labels), 2, -1)

    process_started = time.time()
    futures: dict[int, Future[Path]] = {}
    next_to_schedule = 0
    executor = ThreadPoolExecutor(max_workers=args.prefetch, thread_name_prefix="ctrate-download")
    while next_to_schedule < min(args.prefetch, len(remaining)):
        next_index, next_record = remaining[next_to_schedule]
        futures[next_index] = executor.submit(download_volume, next_record)
        next_to_schedule += 1

    for position, (index, record) in enumerate(remaining, start=1):
        volume_name = record["provisional_lowest_reconstruction_id"]
        remote_bytes = int(record["remote_bytes"])
        if free_bytes(STREAM_ROOT) < max(2 * args.prefetch * remote_bytes, 4 * 1024**3):
            raise RuntimeError("Insufficient temporary free space for the next streamed volume")
        print(
            f"[{len(completed) + 1}/{len(records)}] await {volume_name} "
            f"({remote_bytes / 1024**2:.1f} MiB; prefetch={args.prefetch})",
            flush=True,
        )
        local_path = futures.pop(index).result()
        if next_to_schedule < len(remaining):
            next_index, next_record = remaining[next_to_schedule]
            futures[next_index] = executor.submit(download_volume, next_record)
            next_to_schedule += 1

        sample_started = time.time()
        images = volume = image_features = similarities = probabilities = None
        try:
            images = processor.process_images(local_path)
            volume = processor.to_images_batch(images).cuda()
            with torch.inference_mode():
                image_features = model.encode_image(
                    volume, pool=True, project=True, normalize=True,
                )
                similarities = torch.einsum("bd,lpd->blp", image_features, text_features)
                probabilities = torch.softmax(similarities / TEMPERATURE, dim=-1)
            positive_probabilities = probabilities[0, :, 0].float().cpu().tolist()
            cosine_similarities = similarities[0].float().cpu().tolist()
            prediction = {
                "index": index,
                "volume_name": volume_name,
                "repo_path": record["provisional_repo_path"],
                "remote_bytes": remote_bytes,
                "targets": targets_by_volume[volume_name],
                "positive_probabilities": positive_probabilities,
                "cosine_similarities_positive_negative": cosine_similarities,
                "input_shape": [1, 1, INPUT_SIZE, INPUT_SIZE, INPUT_SIZE],
                "elapsed_seconds": round(time.time() - sample_started, 4),
                "finished_at": now(),
            }
            atomic_json(prediction_dir / f"{index:04d}.json", prediction)
            completed[volume_name] = prediction
        finally:
            if local_path is not None:
                remove_streamed_volume(local_path)
            del images, volume, image_features, similarities, probabilities
            torch.cuda.empty_cache()

        elapsed = time.time() - process_started
        rate = position / elapsed if elapsed else 0
        pending = len(remaining) - position
        eta_seconds = pending / rate if rate else None
        progress.update({
            "status": "running",
            "updated_at": now(),
            "completed_samples": len(completed),
            "last_volume": volume_name,
            "last_sample_seconds": prediction["elapsed_seconds"],
            "process_elapsed_seconds": round(elapsed, 3),
            "estimated_remaining_seconds": round(eta_seconds, 3) if eta_seconds is not None else None,
            "temporary_free_gib": round(free_bytes(STREAM_ROOT) / 1024**3, 3),
            "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 3),
        })
        atomic_json(progress_path, progress)
        print(
            f"[{len(completed)}/{len(records)}] inference {prediction['elapsed_seconds']:.1f}s; "
            f"ETA {eta_seconds / 3600:.2f}h" if eta_seconds is not None else "",
            flush=True,
        )

    executor.shutdown(wait=True)

    completed = completed_predictions(records, prediction_dir)
    if len(completed) == len(records):
        ordered = [completed[record["provisional_lowest_reconstruction_id"]] for record in records]
        metrics = calculate_metrics(ordered, labels)
        summary = {
            "status": "completed",
            "finished_at": now(),
            "official_mapping": preflight["official_mapping"],
            "protocol_resolution": preflight["protocol_resolution"],
            "metrics": metrics,
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "cuda_runtime": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0),
                "colipri": __import__("colipri").__version__,
            },
        }
        checks = metrics["reference_interval_check"]
        summary["strict_official_acceptance"] = all(checks.values())
        atomic_json(RESULT_ROOT / "summary.json", summary)
        progress.update({
            "status": "completed",
            "updated_at": now(),
            "completed_samples": len(completed),
            "strict_official_acceptance": summary["strict_official_acceptance"],
            "metrics": metrics["point_estimate"],
        })
        atomic_json(progress_path, progress)
        print(json.dumps(progress, ensure_ascii=False, indent=2), flush=True)
    else:
        progress.update({
            "status": "partial_process_exit",
            "updated_at": now(),
            "completed_samples": len(completed),
        })
        atomic_json(progress_path, progress)


if __name__ == "__main__":
    main()
