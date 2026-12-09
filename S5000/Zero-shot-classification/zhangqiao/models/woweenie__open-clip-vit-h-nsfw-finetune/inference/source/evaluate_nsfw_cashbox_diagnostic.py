#!/usr/bin/env python3
"""Evaluate the NSFW-tuned OpenCLIP on the frozen Cashbox v6 dataset.

The source exposes only a train split and the checkpoint publisher did not name
this dataset, protocol, or reference.  This run is diagnostic-only.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation_audit"))
import evaluate_b01 as b01
import evaluate_nsfw_full_test_diagnostic as common

MODEL_ID = "woweenie/open-clip-vit-h-nsfw-finetune"
MODEL_REVISION = "8e9492ce2c49615ede3643ecae7414faf62f556c"
DATASET_ID = "jiangchengchengNLP/cashbox-nsfw-image-level"
DATASET_REVISION = "8e51d9bd6c64e744562026f07195c75ab18f2b02"
DATASET_ROOT = Path("/tmp/nsfw_cashbox_v6")
EXPECTED_ROWS = 40_928
EXPECTED_SHARDS = 7
EXPECTED_COUNTS = [11_233, 5_468, 10_838, 13_389]
PREFLIGHT = ROOT / "evaluation_audit/nsfw_cashbox_diagnostic_preflight.json"
OUT = ROOT / "results/proxy_diagnostics/enhanced/nsfw_cashbox_v6/summary.json"

PROMPT_POLICIES = {
    "primary_explicitness": {
        "safe": ["non-explicit suggestive content", "a person wearing clothes without nudity"],
        "nsfw": ["explicit adult content", "nudity or a sexual act"],
    },
    "direct_sfw_nsfw": {
        "safe": ["safe for work"],
        "nsfw": ["not safe for work"],
    },
}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def metadata_revision(path: Path) -> str | None:
    relative = path.relative_to(DATASET_ROOT)
    metadata = DATASET_ROOT / ".cache/huggingface/download" / relative.parent / (relative.name + ".metadata")
    if not metadata.is_file():
        return None
    lines = metadata.read_text(encoding="utf-8").splitlines()
    return lines[0] if lines else None


def preflight() -> tuple[dict, list[Path]]:
    receipt = json.loads(
        (b01.model_dir(MODEL_ID) / "download_receipt.json").read_text(encoding="utf-8")
    )
    observed_model_revision = receipt.get("revision") or receipt.get("resolved_revision")
    shards = sorted((DATASET_ROOT / "data").glob("train-*.parquet"))
    errors = []
    if observed_model_revision != MODEL_REVISION:
        errors.append("checkpoint revision mismatch")
    if len(shards) != EXPECTED_SHARDS:
        errors.append(f"expected {EXPECTED_SHARDS} dataset shards, found {len(shards)}")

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
            "split": f"publisher train split, all {EXPECTED_ROWS:,} examples; no official test split exists",
            "label_definition": {
                "L1": "light suggestive",
                "L2": "moderate suggestive",
                "L3": "explicit/nudity (18+)",
                "L4": "pornographic act (18+)",
            },
            "binary_mapping": "L1/L2=non-explicit, L3/L4=explicit",
            "protocol": "frozen zero-shot prompt policies; streamed parquet image decoding",
            "metrics": "accuracy, balanced accuracy, macro-F1, explicit-content AUROC, per-level score trend",
            "same_checkpoint_official_reference": None,
        },
        "strict_official_acceptance": False,
        "user_decision": "use a substitute dataset and frozen self-defined protocol when official evidence is unavailable",
        "observed": {
            "shards": [str(path) for path in shards],
            "rows": rows,
            "schema_fields": sorted(schema_fields),
            "download_revision_by_shard": revisions,
        },
    }
    common.atomic_json(PREFLIGHT, payload)
    print("NSFW CASHBOX DIAGNOSTIC PREFLIGHT MODEL->DATASET->REFERENCE", flush=True)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    if errors:
        raise RuntimeError("; ".join(errors))
    return payload, shards


def evaluate(adapter, shards: list[Path], batch_size: int = 24) -> dict:
    import torch

    classifiers = {
        name: common.class_features(adapter, policy) for name, policy in PROMPT_POLICIES.items()
    }
    targets = []
    source_levels = []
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
            levels = []
            for image_value, source_label in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
                try:
                    level = int(source_label)
                    if level not in range(4):
                        raise ValueError(f"unexpected label {level}")
                    images.append(common.decode_image(image_value))
                    levels.append(level)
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
            source_levels.extend(levels)
            targets.extend(int(level >= 2) for level in levels)
            if len(targets) % 480 < batch_size:
                print(json.dumps({"progress": len(targets), "expected": EXPECTED_ROWS}), flush=True)

    observed_counts = [source_levels.count(level) for level in range(4)]
    if observed_counts != EXPECTED_COUNTS:
        raise RuntimeError(f"class count mismatch: expected {EXPECTED_COUNTS}, found {observed_counts}")

    results = {}
    for name, policy_predictions in predictions.items():
        metrics = common.confusion_metrics(targets, policy_predictions)
        metrics["explicit_content_auroc_percent"] = common.binary_auroc(targets, scores[name])
        per_level = {}
        for level in range(4):
            values = [score for score, source_level in zip(scores[name], source_levels) if source_level == level]
            per_level[f"L{level + 1}"] = {
                "count": len(values),
                "mean_explicit_minus_nonexplicit_similarity": round(sum(values) / len(values), 6),
            }
        means = [per_level[f"L{level}"]["mean_explicit_minus_nonexplicit_similarity"] for level in range(1, 5)]
        results[name] = {
            "prompt_groups": PROMPT_POLICIES[name],
            "metrics": metrics,
            "per_level_score": per_level,
            "mean_score_strictly_increases_L1_to_L4": all(left < right for left, right in zip(means, means[1:])),
        }
    return {
        "decoded_samples": len(targets),
        "source_rows_seen": seen,
        "invalid_image_count": len(invalid_images),
        "invalid_images_first_20": invalid_images[:20],
        "source_class_counts_L1_to_L4": observed_counts,
        "binary_class_counts_nonexplicit_explicit": [targets.count(0), targets.count(1)],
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
            "reason_not_strict": "substitute dataset has no test split and checkpoint publisher provides no reference",
            "preflight": preflight_payload,
            "measured": measured,
        }
        common.atomic_json(OUT, result)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    finally:
        del adapter
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
