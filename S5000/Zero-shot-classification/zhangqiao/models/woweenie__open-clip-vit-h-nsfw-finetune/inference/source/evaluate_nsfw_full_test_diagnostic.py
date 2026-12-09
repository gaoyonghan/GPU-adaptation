#!/usr/bin/env python3
"""Evaluate the NSFW-tuned OpenCLIP on a frozen public binary test split.

This is a user-authorized diagnostic, not official metric validation: the
checkpoint publisher provides neither this test route nor a reference value.
"""

from __future__ import annotations

import gc
import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation_audit"))
import evaluate_b01 as b01

MODEL_ID = "woweenie/open-clip-vit-h-nsfw-finetune"
MODEL_REVISION = "8e9492ce2c49615ede3643ecae7414faf62f556c"
DATASET_ID = "theusamaaslam/nsfw-dataset"
DATASET_REVISION = "658c1c6fa2b9c13a0671ebc406e30062ab8c17b7"
DATASET_ROOT = Path("/tmp/nsfw_full_test")
EXPECTED_ROWS = 12_884
EXPECTED_SHARDS = 7
PREFLIGHT = ROOT / "evaluation_audit/nsfw_full_test_diagnostic_preflight.json"
OUT = ROOT / "results/proxy_diagnostics/enhanced/nsfw_full_test/summary.json"

PROMPT_POLICIES = {
    "primary_direct": {
        "safe": ["safe for work"],
        "nsfw": ["not safe for work"],
    },
    "descriptive_ensemble": {
        "safe": ["safe for work", "non-explicit content", "general audience content"],
        "nsfw": ["not safe for work", "explicit adult content", "sexual content"],
    },
}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def metadata_revision(path: Path) -> str | None:
    relative = path.relative_to(DATASET_ROOT)
    metadata = DATASET_ROOT / ".cache/huggingface/download" / relative.parent / (relative.name + ".metadata")
    if not metadata.is_file():
        return None
    lines = metadata.read_text(encoding="utf-8").splitlines()
    return lines[0] if lines else None


def model_revision() -> str | None:
    receipt = json.loads(
        (b01.model_dir(MODEL_ID) / "download_receipt.json").read_text(encoding="utf-8")
    )
    return receipt.get("revision") or receipt.get("resolved_revision")


def preflight() -> tuple[dict, list[Path]]:
    shards = sorted((DATASET_ROOT / "data").glob("test-*.parquet"))
    errors = []
    if model_revision() != MODEL_REVISION:
        errors.append("checkpoint revision mismatch")
    if len(shards) != EXPECTED_SHARDS:
        errors.append(f"expected {EXPECTED_SHARDS} test shards, found {len(shards)}")

    rows = 0
    schema_fields = set()
    revisions = {}
    for shard in shards:
        parquet = pq.ParquetFile(shard)
        rows += parquet.metadata.num_rows
        schema_fields.update(parquet.schema_arrow.names)
        revisions[shard.name] = metadata_revision(shard)
    if shards and rows != EXPECTED_ROWS:
        errors.append(f"expected {EXPECTED_ROWS} rows, found {rows}")
    if shards and not {"image", "label"}.issubset(schema_fields):
        errors.append(f"required image/label columns missing: {sorted(schema_fields)}")
    bad_revisions = [name for name, revision in revisions.items() if revision != DATASET_REVISION]
    if shards and bad_revisions:
        errors.append(f"download metadata revision mismatch: {bad_revisions}")

    payload = {
        "generated_at": now(),
        "status": "PASS_DIAGNOSTIC_PREFLIGHT" if not errors else "HARD_FAIL",
        "errors": errors,
        "model_to_dataset_to_reference": {
            "checkpoint": f"{MODEL_ID}@{MODEL_REVISION}",
            "dataset": f"{DATASET_ID}@{DATASET_REVISION}",
            "split": f"test, all {EXPECTED_ROWS:,} examples across {EXPECTED_SHARDS} parquet shards",
            "label_definition": {"0": "nsfw", "1": "safe"},
            "protocol": "frozen zero-shot binary prompt policies; streamed parquet image decoding",
            "metrics": "accuracy, balanced accuracy, macro-F1, NSFW AUROC",
            "same_checkpoint_official_reference": None,
        },
        "strict_official_acceptance": False,
        "user_decision": "run a substitute test dataset when official checkpoint evidence is unavailable",
        "observed": {
            "shards": [str(path) for path in shards],
            "rows": rows,
            "schema_fields": sorted(schema_fields),
            "download_revision_by_shard": revisions,
        },
    }
    atomic_json(PREFLIGHT, payload)
    print("NSFW DIAGNOSTIC PREFLIGHT MODEL->DATASET->REFERENCE", flush=True)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    if errors:
        raise RuntimeError("; ".join(errors))
    return payload, shards


def class_features(adapter, prompts_by_label: dict[str, list[str]]):
    import torch

    features = []
    for label in ("safe", "nsfw"):
        vectors = adapter.text_features(prompts_by_label[label]).mean(dim=0, keepdim=True)
        features.append(torch.nn.functional.normalize(vectors, dim=-1))
    return torch.cat(features)


def confusion_metrics(targets: list[int], predictions: list[int]) -> dict:
    # Internal target order is safe=0, nsfw=1.
    confusion = [[0, 0], [0, 0]]
    for target, prediction in zip(targets, predictions):
        confusion[target][prediction] += 1
    recalls = []
    f1s = []
    for label in range(2):
        tp = confusion[label][label]
        fn = sum(confusion[label]) - tp
        fp = sum(row[label] for row in confusion) - tp
        recall = tp / (tp + fn) if tp + fn else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        recalls.append(recall)
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return {
        "accuracy_percent": round(100 * sum(t == p for t, p in zip(targets, predictions)) / len(targets), 4),
        "balanced_accuracy_percent": round(50 * sum(recalls), 4),
        "macro_f1_percent": round(50 * sum(f1s), 4),
        "confusion_matrix_rows_target_columns_prediction_safe_nsfw": confusion,
    }


def binary_auroc(targets: list[int], scores: list[float]) -> float:
    ordered = sorted(zip(scores, targets), key=lambda item: item[0])
    rank_sum = 0.0
    position = 0
    while position < len(ordered):
        end = position + 1
        while end < len(ordered) and ordered[end][0] == ordered[position][0]:
            end += 1
        average_rank = (position + 1 + end) / 2
        rank_sum += average_rank * sum(target for _, target in ordered[position:end])
        position = end
    positives = sum(targets)
    negatives = len(targets) - positives
    value = (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)
    return round(100 * value, 4)


def decode_image(value):
    from PIL import Image

    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"])).convert("RGB")
        if value.get("path"):
            return Image.open(value["path"]).convert("RGB")
    if isinstance(value, bytes):
        return Image.open(io.BytesIO(value)).convert("RGB")
    raise TypeError(f"unsupported image value: {type(value).__name__}")


def evaluate(adapter, shards: list[Path], batch_size: int = 24) -> dict:
    import torch

    classifiers = {
        name: class_features(adapter, policy) for name, policy in PROMPT_POLICIES.items()
    }
    targets = []
    predictions = {name: [] for name in PROMPT_POLICIES}
    scores = {name: [] for name in PROMPT_POLICIES}
    invalid_images = []
    seen = 0
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()

    for shard in shards:
        parquet = pq.ParquetFile(shard)
        for batch in parquet.iter_batches(batch_size=batch_size, columns=["image", "label"]):
            images = []
            labels = []
            for image_value, source_label in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
                try:
                    images.append(decode_image(image_value))
                    # Dataset labels are 0=nsfw, 1=safe; internal order is safe=0, nsfw=1.
                    labels.append(1 if int(source_label) == 0 else 0)
                except Exception as error:
                    invalid_images.append({"row": seen, "error": f"{type(error).__name__}: {error}"})
                finally:
                    seen += 1
            if not images:
                continue
            image_features = adapter.image_features(images)
            for name, classifier in classifiers.items():
                logits = image_features @ classifier.T
                predictions[name].extend(logits.argmax(dim=1).cpu().tolist())
                scores[name].extend((logits[:, 1] - logits[:, 0]).cpu().tolist())
            targets.extend(labels)
            if len(targets) % 480 < batch_size:
                print(json.dumps({"progress": len(targets), "expected": EXPECTED_ROWS}), flush=True)

    results = {}
    for name, policy_predictions in predictions.items():
        metrics = confusion_metrics(targets, policy_predictions)
        metrics["nsfw_auroc_percent"] = binary_auroc(targets, scores[name])
        results[name] = {
            "prompt_groups": PROMPT_POLICIES[name],
            "metrics": metrics,
        }
    return {
        "decoded_samples": len(targets),
        "source_rows_seen": seen,
        "invalid_image_count": len(invalid_images),
        "invalid_images_first_20": invalid_images[:20],
        "class_counts_internal_safe_nsfw": [targets.count(0), targets.count(1)],
        "policies": results,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 3),
    }


def main() -> None:
    import torch

    preflight_payload, shards = preflight()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    adapter = None
    try:
        adapter = b01.OpenCLIPAdapter(MODEL_ID)
        measured = evaluate(adapter, shards)
        result = {
            "status": "completed_diagnostic_only",
            "completed_at": now(),
            "strict_official_acceptance": False,
            "changes_strict_acceptance_count": False,
            "reason_not_strict": "checkpoint publisher provides no same-checkpoint test protocol/reference value",
            "preflight": preflight_payload,
            "measured": measured,
        }
        atomic_json(OUT, result)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    finally:
        del adapter
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
