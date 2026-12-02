#!/usr/bin/env python3
"""Compare DanbooruCLIP with its CLIP-L/14 base on frozen recent posts.

Images, the metadata byte range, sample selection, captions, and tag vocabulary
are frozen.  No same-checkpoint official evaluator/reference exists, so the
result remains diagnostic-only regardless of performance.
"""

from __future__ import annotations

import gc
import io
import json
import math
import random
import re
import sys
import tarfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation_audit"))
import evaluate_b01 as b01

MODEL_ID = "OysterQAQ/DanbooruCLIP"
MODEL_REVISION = "aa2e603035bdf3e414e349f98ab2f9d3f6b43c5d"
BASE_ID = "openai/clip-vit-large-patch14"
BASE_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
DATASET_ID = "nyanko7/danbooru2023"
DATASET_REVISION = "4ddd8c6504b1381716bbeb2cb3f502eeb14e48d2"
DATASET_ROOT = Path("/tmp/danbooru2023_temporal_test")
IMAGE_ARCHIVES = [DATASET_ROOT / "recent" / f"data-{number:04d}.tar" for number in range(1000, 1016)]
METADATA_TAIL = DATASET_ROOT / "metadata/posts_tail_256m.json.part"
EXPECTED_METADATA_TAIL_BYTES = 256 * 1024 * 1024
MODEL_CARD_UPDATE = "2023-07-17"
SEED = 20260910
TARGET_SAMPLES = 512
MINIMUM_SAMPLES = 256
TAG_VOCAB_SIZE = 128
MANIFEST = ROOT / f"evaluation_audit/danbooru_recent_manifest_seed{SEED}_n{TARGET_SAMPLES}.json"
PREFLIGHT = ROOT / "evaluation_audit/danbooru_recent_tags_diagnostic_preflight.json"
OUT = ROOT / "results/proxy_diagnostics/enhanced/danbooru_recent_tags/summary.json"
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
TAG_PATTERN = re.compile(r"^[A-Za-z0-9_()'!?-]+$")


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def receipt_revision(model_id: str) -> str | None:
    receipt = json.loads((b01.model_dir(model_id) / "download_receipt.json").read_text(encoding="utf-8"))
    return receipt.get("revision") or receipt.get("resolved_revision")


def download_metadata_revision(path: Path) -> str | None:
    relative = path.relative_to(DATASET_ROOT)
    metadata = DATASET_ROOT / ".cache/huggingface/download" / relative.parent / (relative.name + ".metadata")
    if not metadata.is_file():
        return None
    lines = metadata.read_text(encoding="utf-8").splitlines()
    return lines[0] if lines else None


def archive_members() -> dict[int, dict]:
    records = {}
    for archive_path in IMAGE_ARCHIVES:
        with tarfile.open(archive_path, "r:") as archive:
            for member in archive.getmembers():
                suffix = Path(member.name).suffix.lower()
                if not member.isfile() or suffix not in SUPPORTED_SUFFIXES:
                    continue
                try:
                    post_id = int(Path(member.name).stem)
                except ValueError:
                    continue
                if post_id in records:
                    raise RuntimeError(f"duplicate post ID across image archives: {post_id}")
                records[post_id] = {
                    "post_id": post_id,
                    "image_archive": str(archive_path),
                    "image_member": member.name,
                    "image_size_bytes": member.size,
                }
    return records


def parse_metadata_tail(wanted_ids: set[int]) -> dict[int, dict]:
    found = {}
    with METADATA_TAIL.open("rb") as stream:
        stream.readline()  # The suffix byte range starts inside one JSON record.
        for line in stream:
            if not line.startswith(b'{"id":'):
                continue
            comma = line.find(b",")
            if comma < 7:
                continue
            try:
                post_id = int(line[6:comma])
            except ValueError:
                continue
            if post_id not in wanted_ids:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            found[post_id] = record
    return found


def clean_tags(value: str) -> list[str]:
    return [tag for tag in value.split() if TAG_PATTERN.fullmatch(tag)]


def caption_for(record: dict) -> str:
    characters = clean_tags(record.get("tag_string_character", ""))[:4]
    copyrights = [tag for tag in clean_tags(record.get("tag_string_copyright", "")) if tag != "original"][:3]
    general = [
        tag for tag in clean_tags(record.get("tag_string_general", ""))
        if "girl" not in tag and "boy" not in tag
    ][:20]
    if copyrights:
        characters = [re.sub(r"\([^)]*\)", "", tag).strip("_") for tag in characters]

    def readable(tags: list[str]) -> str:
        return ", ".join(tag.replace("_", " ") for tag in tags if tag)

    parts = []
    if characters:
        parts.append(readable(characters))
    if copyrights:
        parts.append("from " + readable(copyrights))
    if general:
        parts.append("with " + readable(general))
    return " ".join(parts).strip()


def build_manifest() -> dict:
    if MANIFEST.is_file():
        payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if (
            payload.get("dataset_revision") == DATASET_REVISION
            and payload.get("seed") == SEED
            and len(payload.get("samples", [])) >= MINIMUM_SAMPLES
        ):
            return payload

    members = archive_members()
    metadata = parse_metadata_tail(set(members))
    candidates = []
    for post_id, image_record in members.items():
        record = metadata.get(post_id)
        if not record:
            continue
        if record.get("is_deleted") or record.get("is_banned") or record.get("is_flagged"):
            continue
        created_at = str(record.get("created_at") or "")
        if not created_at or created_at[:10] <= MODEL_CARD_UPDATE:
            continue
        general_tags = clean_tags(record.get("tag_string_general", ""))
        caption = caption_for(record)
        if len(general_tags) < 5 or not caption:
            continue
        candidates.append({
            **image_record,
            "created_at": created_at,
            "rating": record.get("rating"),
            "caption": caption,
            "general_tags": general_tags,
            "character_tags": clean_tags(record.get("tag_string_character", "")),
            "copyright_tags": clean_tags(record.get("tag_string_copyright", "")),
        })

    random.Random(SEED).shuffle(candidates)
    selected = candidates[:TARGET_SAMPLES]
    if len(selected) < MINIMUM_SAMPLES:
        raise RuntimeError(
            f"only {len(selected)} eligible joined samples; minimum is {MINIMUM_SAMPLES} "
            f"from {len(members)} images and {len(metadata)} matched metadata records"
        )
    if len({record["caption"] for record in selected}) != len(selected):
        seen = set()
        unique = []
        for record in candidates:
            if record["caption"] in seen:
                continue
            seen.add(record["caption"])
            unique.append(record)
            if len(unique) == TARGET_SAMPLES:
                break
        selected = unique
    if len(selected) < MINIMUM_SAMPLES:
        raise RuntimeError(f"only {len(selected)} samples remain after caption deduplication")

    payload = {
        "generated_at": now(),
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "metadata_source": {
            "file": str(METADATA_TAIL),
            "selection": "last 256 MiB HTTP byte range of revision-pinned metadata/posts.json",
            
        },
        "image_archive_count": len(IMAGE_ARCHIVES),
        "image_member_count": len(members),
        "joined_metadata_count": len(metadata),
        "eligible_count": len(candidates),
        "seed": SEED,
        "selection": f"shuffle eligible joined records with Python random seed {SEED}; first {TARGET_SAMPLES}",
        "caption_protocol": "model-card-aligned character, copyright, then up to 20 general tags; underscores replaced by spaces",
        "samples": selected,
    }
    atomic_json(MANIFEST, payload)
    return payload


def preflight() -> dict:
    errors = []
    if receipt_revision(MODEL_ID) != MODEL_REVISION:
        errors.append("DanbooruCLIP checkpoint revision mismatch")
    if receipt_revision(BASE_ID) != BASE_REVISION:
        errors.append("base CLIP checkpoint revision mismatch")
    missing = [str(path) for path in IMAGE_ARCHIVES if not path.is_file()]
    if missing:
        errors.append(f"missing {len(missing)} recent image archives")
    bad_revisions = [
        path.name for path in IMAGE_ARCHIVES
        if path.is_file() and download_metadata_revision(path) != DATASET_REVISION
    ]
    if bad_revisions:
        errors.append(f"image archive revision mismatch: {bad_revisions}")
    if not METADATA_TAIL.is_file():
        errors.append("missing revision-pinned posts.json suffix byte range")
    elif METADATA_TAIL.stat().st_size != EXPECTED_METADATA_TAIL_BYTES:
        errors.append(
            f"metadata suffix size mismatch: {METADATA_TAIL.stat().st_size} != {EXPECTED_METADATA_TAIL_BYTES}"
        )

    payload = {
        "generated_at": now(),
        "status": "PASS_DIAGNOSTIC_PREFLIGHT" if not errors else "HARD_FAIL",
        "errors": errors,
        "model_to_dataset_to_reference": [
            {
                "checkpoint": f"{MODEL_ID}@{MODEL_REVISION}",
                "dataset": f"{DATASET_ID}@{DATASET_REVISION}",
                "split": "self-defined deterministic sample from recent/data-1000..1015",
                "protocol": "model-card-aligned caption retrieval and 128-tag retrieval",
                "metrics": "bidirectional Recall@1/5/10, nDCG@10, MRR; tag mAP/precision/recall@K",
                "same_checkpoint_official_reference": None,
            },
            {
                "checkpoint": f"{BASE_ID}@{BASE_REVISION}",
                "dataset": f"{DATASET_ID}@{DATASET_REVISION}",
                "split": "identical frozen sample",
                "protocol": "identical captions, tags, preprocessing family, and metrics",
                "reference_role": "diagnostic CLIP-L/14 baseline, not an official acceptance reference",
            },
        ],
        "strict_official_acceptance": False,
        "user_decision": "run a substitute dataset with a frozen self-defined protocol when official evidence is unavailable",
        "frozen_assets": {
            "image_archives": [str(path) for path in IMAGE_ARCHIVES],
            "metadata_tail": str(METADATA_TAIL),
            "metadata_tail_bytes": METADATA_TAIL.stat().st_size if METADATA_TAIL.is_file() else 0,
        },
    }
    atomic_json(PREFLIGHT, payload)
    print("DANBOORU DIAGNOSTIC PREFLIGHT MODEL->DATASET->REFERENCE", flush=True)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    if errors:
        raise RuntimeError("; ".join(errors))
    return payload


def load_image_batch(samples: list[dict]):
    from PIL import Image

    by_archive = {}
    for position, sample in enumerate(samples):
        by_archive.setdefault(sample["image_archive"], []).append((position, sample))
    images = [None] * len(samples)
    for archive_name, records in by_archive.items():
        with tarfile.open(archive_name, "r:") as archive:
            for position, sample in records:
                extracted = archive.extractfile(sample["image_member"])
                if extracted is None:
                    raise RuntimeError(f"missing tar member: {sample['image_member']}")
                with Image.open(io.BytesIO(extracted.read())) as source:
                    images[position] = source.convert("RGB").copy()
    return images


def encode_texts(adapter, texts: list[str], batch_size: int = 128):
    import torch

    chunks = []
    for offset in range(0, len(texts), batch_size):
        chunks.append(adapter.text_features(texts[offset:offset + batch_size]).cpu())
    return torch.cat(chunks)


def encode_images(adapter, samples: list[dict], batch_size: int = 16):
    import torch

    chunks = []
    for offset in range(0, len(samples), batch_size):
        batch = samples[offset:offset + batch_size]
        chunks.append(adapter.image_features(load_image_batch(batch)).cpu())
        if (offset + len(batch)) % 128 == 0:
            print(json.dumps({"image_progress": offset + len(batch), "total": len(samples)}), flush=True)
    return torch.cat(chunks)


def paired_retrieval(query_features, candidate_features) -> dict:
    similarities = query_features @ candidate_features.T
    ranks = []
    for index in range(similarities.shape[0]):
        order = similarities[index].argsort(descending=True)
        rank = int((order == index).nonzero(as_tuple=False)[0, 0]) + 1
        ranks.append(rank)
    return {
        "recall_at_1": round(sum(rank <= 1 for rank in ranks) / len(ranks), 6),
        "recall_at_5": round(sum(rank <= 5 for rank in ranks) / len(ranks), 6),
        "recall_at_10": round(sum(rank <= 10 for rank in ranks) / len(ranks), 6),
        "ndcg_at_10": round(sum((1 / math.log2(rank + 1)) if rank <= 10 else 0 for rank in ranks) / len(ranks), 6),
        "mean_reciprocal_rank": round(sum(1 / rank for rank in ranks) / len(ranks), 6),
        "median_rank": sorted(ranks)[len(ranks) // 2],
    }


def tag_metrics(image_features, tag_features, relevant: list[set[int]]) -> dict:
    similarities = image_features @ tag_features.T
    rankings = similarities.argsort(dim=1, descending=True).tolist()
    precisions = {5: [], 10: []}
    recalls = {5: [], 10: []}
    average_precisions = []
    for ranking, positives in zip(rankings, relevant):
        if not positives:
            continue
        for k in (5, 10):
            hits = sum(index in positives for index in ranking[:k])
            precisions[k].append(hits / k)
            recalls[k].append(hits / len(positives))
        hits = 0
        precision_sum = 0.0
        for rank, index in enumerate(ranking, start=1):
            if index in positives:
                hits += 1
                precision_sum += hits / rank
        average_precisions.append(precision_sum / len(positives))
    return {
        "evaluated_images": len(average_precisions),
        "mean_average_precision": round(sum(average_precisions) / len(average_precisions), 6),
        "mean_precision_at_5": round(sum(precisions[5]) / len(precisions[5]), 6),
        "mean_recall_at_5": round(sum(recalls[5]) / len(recalls[5]), 6),
        "mean_precision_at_10": round(sum(precisions[10]) / len(precisions[10]), 6),
        "mean_recall_at_10": round(sum(recalls[10]) / len(recalls[10]), 6),
    }


def evaluate_model(model_id: str, samples: list[dict], tag_vocabulary: list[str]) -> dict:
    import torch

    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    adapter = b01.TransformersAdapter(model_id)
    captions = [sample["caption"] for sample in samples]
    image_features = encode_images(adapter, samples)
    caption_features = encode_texts(adapter, captions)
    tag_features = encode_texts(adapter, [tag.replace("_", " ") for tag in tag_vocabulary])
    tag_to_index = {tag: index for index, tag in enumerate(tag_vocabulary)}
    relevant = [
        {tag_to_index[tag] for tag in sample["general_tags"] if tag in tag_to_index}
        for sample in samples
    ]
    result = {
        "model_id": model_id,
        "model_revision": receipt_revision(model_id),
        "caption_text_to_image": paired_retrieval(caption_features, image_features),
        "caption_image_to_text": paired_retrieval(image_features, caption_features),
        "tag_retrieval": tag_metrics(image_features, tag_features, relevant),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 3),
    }
    del tag_features, caption_features, image_features, adapter
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    import torch

    preflight_payload = preflight()
    manifest = build_manifest()
    samples = manifest["samples"]
    frequencies = Counter(tag for sample in samples for tag in set(sample["general_tags"]))
    tag_vocabulary = [tag for tag, _ in frequencies.most_common(TAG_VOCAB_SIZE)]
    if len(tag_vocabulary) != TAG_VOCAB_SIZE:
        raise RuntimeError(f"tag vocabulary has only {len(tag_vocabulary)} entries")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    base = evaluate_model(BASE_ID, samples, tag_vocabulary)
    tuned = evaluate_model(MODEL_ID, samples, tag_vocabulary)
    retrieval_keys = ["recall_at_1", "recall_at_5", "recall_at_10"]
    base_mean_recall = sum(
        base[direction][key]
        for direction in ("caption_text_to_image", "caption_image_to_text")
        for key in retrieval_keys
    ) / 6
    tuned_mean_recall = sum(
        tuned[direction][key]
        for direction in ("caption_text_to_image", "caption_image_to_text")
        for key in retrieval_keys
    ) / 6
    comparison = {
        "caption_bidirectional_mean_recall": {
            "base": round(base_mean_recall, 6),
            "danbooru_tuned": round(tuned_mean_recall, 6),
            "absolute_delta": round(tuned_mean_recall - base_mean_recall, 6),
        },
        "tag_mean_average_precision": {
            "base": base["tag_retrieval"]["mean_average_precision"],
            "danbooru_tuned": tuned["tag_retrieval"]["mean_average_precision"],
            "absolute_delta": round(
                tuned["tag_retrieval"]["mean_average_precision"]
                - base["tag_retrieval"]["mean_average_precision"], 6,
            ),
        },
    }
    supports_specialization = (
        comparison["caption_bidirectional_mean_recall"]["absolute_delta"] > 0
        and comparison["tag_mean_average_precision"]["absolute_delta"] > 0
    )
    result = {
        "status": "completed_diagnostic_only",
        "completed_at": now(),
        "strict_official_acceptance": False,
        "changes_strict_acceptance_count": False,
        "user_relaxed_acceptance": None,
        "reason_not_strict": "checkpoint publisher provides no fixed held-out split, evaluator, or reference value",
        "diagnostic_supports_domain_specialization": supports_specialization,
        "preflight": preflight_payload,
        "manifest": str(MANIFEST),
        "sample_count": len(samples),
        "sample_created_at_range": [
            min(sample["created_at"] for sample in samples),
            max(sample["created_at"] for sample in samples),
        ],
        "tag_vocabulary_size": len(tag_vocabulary),
        "tag_vocabulary_selection": "top 128 document-frequency general tags on the frozen sample; identical for both models",
        "base": base,
        "danbooru_tuned": tuned,
        "comparison": comparison,
    }
    atomic_json(OUT, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
