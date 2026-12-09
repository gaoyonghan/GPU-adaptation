#!/usr/bin/env python3
"""Deterministic ObjectNet MVT diagnostic for the GmP TEXT/SMOOTH variants."""

from __future__ import annotations

import argparse
import collections
import csv
import gc
import json
import platform
import time
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "zer0int/CLIP-GmP-ViT-L-14"
MODEL_DIR = ROOT / "models/zer0int/CLIP-GmP-ViT-L-14"
DATA_ROOT = Path("/tmp/objectnet_mvt/extracted/data_release_2023")
CSV_PATH = DATA_ROOT / "human_responses.csv"
IMAGE_ROOT = DATA_ROOT / "cropped_images"
SOURCE_EVALUATOR = (
    ROOT
    / "evaluation_audit/reference_evidence/additional_routes/"
    "zer0int_current_eval_benchmark_zs_mvt_objectnet.py"
)
OUTPUT = ROOT / "results/zer0int_gmp_mvt_diagnostic/summary.json"
EXPECTED = {
    "response_rows": 200382,
    "unique_images": 4771,
    "archive_images": 5000,
    "labels": 50,
}
VARIANTS = {
    "TEXT": {
        "weight": MODEL_DIR / "model.safetensors",
        "source_weight": MODEL_DIR / "ViT-L-14-TEXT-detail-improved-hiT-GmP-HF.safetensors",
        "load": "default HF checkpoint; proved tensor-equivalent to named TEXT source",
    },
    "SMOOTH": {
        "weight": MODEL_DIR / "ViT-L-14-BEST-smooth-GmP-HF-format.safetensors",
        "source_weight": MODEL_DIR / "ViT-L-14-BEST-smooth-GmP-HF-format.safetensors",
        "load": "overlay named SMOOTH tensors on unchanged base CLIP tensors",
    },
}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", action="append", choices=tuple(VARIANTS))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def dataset_records() -> tuple[list[dict[str, Any]], list[str], dict[str, Path]]:
    by_image: dict[str, dict[str, Any]] = {}
    labels: list[str] = []
    label_seen: set[str] = set()
    response_rows = 0
    with CSV_PATH.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            response_rows += 1
            image = row["image"]
            label = row["label"]
            objectnet = row["objectnet"] == "True"
            if label not in label_seen:
                label_seen.add(label)
                labels.append(label)
            previous = by_image.get(image)
            if previous is None:
                by_image[image] = {
                    "image": image,
                    "label": label,
                    "objectnet": objectnet,
                    "response_weight": 1,
                }
            else:
                if previous["label"] != label or previous["objectnet"] != objectnet:
                    raise RuntimeError(f"inconsistent metadata across responses for {image}")
                previous["response_weight"] += 1

    image_paths: dict[str, Path] = {}
    archive_images = 0
    for path in IMAGE_ROOT.glob("*/*"):
        if not path.is_file():
            continue
        archive_images += 1
        if path.name in image_paths:
            raise RuntimeError(f"duplicate image basename in archive: {path.name}")
        image_paths[path.name] = path
    missing = sorted(set(by_image) - set(image_paths))
    if missing:
        raise RuntimeError(f"CSV images missing from archive: {missing[:5]}")
    if response_rows != EXPECTED["response_rows"]:
        raise RuntimeError(f"expected {EXPECTED['response_rows']} response rows, found {response_rows}")
    if len(by_image) != EXPECTED["unique_images"]:
        raise RuntimeError(f"expected {EXPECTED['unique_images']} unique images, found {len(by_image)}")
    if archive_images != EXPECTED["archive_images"]:
        raise RuntimeError(f"expected {EXPECTED['archive_images']} archive images, found {archive_images}")
    if len(labels) != EXPECTED["labels"]:
        raise RuntimeError(f"expected {EXPECTED['labels']} labels, found {len(labels)}")
    return list(by_image.values()), labels, image_paths


def preflight(selected: list[str]) -> tuple[dict[str, Any], list[dict[str, Any]], list[str], dict[str, Path]]:
    receipt = json.loads((MODEL_DIR / "download_receipt.json").read_text(encoding="utf-8"))
    if receipt.get("model_id") != MODEL_ID or not receipt.get("revision"):
        raise RuntimeError("checkpoint receipt ID/revision mismatch")
    outer_zip = Path("/tmp/objectnet_mvt/flash_data_release_2023.zip")
    inner_zip = DATA_ROOT / "cropped_images.zip"
    records, labels, image_paths = dataset_records()
    variant_rows = []
    for name in selected:
        item = VARIANTS[name]
        for key in ("weight", "source_weight"):
            if not item[key].is_file():
                raise RuntimeError(f"missing {name} {key}: {item[key]}")
        variant_rows.append(
            {
                "variant": name,
                "checkpoint": f"{MODEL_ID}@{receipt['revision']}",
                "weight_path": str(item["weight"].relative_to(ROOT)),
                "load": item["load"],
                "dataset": "ObjectNet MVT data_release_2023",
                "protocol": "publisher current deterministic global 50-label vocabulary",
                "metric": "response-row-weighted zero-shot accuracy",
                "published_reference": "approximately 0.91 for TEXT and SMOOTH",
                "same_checkpoint_same_deterministic_protocol_reference": None,
                "scope": "diagnostic_only_not_official_acceptance",
            }
        )
    mapping = {
        "generated_at": now(),
        "status": "PASS_DIAGNOSTIC",
        "strict_official_acceptance": False,
        "model_to_dataset_to_reference": variant_rows,
        "dataset": {
            "homepage": "https://objectnet.dev/mvt/",
            "download": "https://objectnet.dev/mvt/data_release/flash_data_release_2023.zip",
            "response_rows": sum(row["response_weight"] for row in records),
            "unique_evaluated_images": len(records),
            "archive_images": len(image_paths),
            "labels": len(labels),
        },
        "protocol_source": {
            "path": str(SOURCE_EVALUATOR.relative_to(ROOT)),
            "optimization": (
                "encode each unique image once and weight correctness by its CSV response count; "
                "equivalent to the publisher evaluator repeating identical image/label rows"
            ),
        },
    }
    print("PREFLIGHT model-to-dataset-to-reference mapping", flush=True)
    print(json.dumps(mapping, ensure_ascii=False, indent=2), flush=True)
    return mapping, records, labels, image_paths


class VariantAdapter:
    def __init__(self, variant: str):
        import torch
        from safetensors import safe_open
        from transformers import AutoModel, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            MODEL_DIR, local_files_only=True, torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        ).eval()
        self.overlay = None
        if variant == "SMOOTH":
            source_path = VARIANTS[variant]["source_weight"]
            state = self.model.state_dict()
            loaded = []
            with torch.no_grad(), safe_open(source_path, framework="pt", device="cpu") as source:
                for source_key in source.keys():
                    target_key = "text_projection.weight" if source_key == "text_projection" else source_key
                    if target_key not in state:
                        raise RuntimeError(f"SMOOTH tensor has no model target: {source_key}")
                    value = source.get_tensor(source_key)
                    if source_key == "text_projection":
                        value = value.T
                    if tuple(value.shape) != tuple(state[target_key].shape):
                        raise RuntimeError(f"SMOOTH tensor shape mismatch: {source_key}")
                    state[target_key].copy_(value.to(dtype=state[target_key].dtype))
                    loaded.append(target_key)
            if len(loaded) != 587 or len(set(loaded)) != 587:
                raise RuntimeError(f"expected 587 unique SMOOTH tensors, loaded {len(set(loaded))}")
            self.overlay = {
                "source": str(source_path.relative_to(ROOT)),
                "loaded_tensors": len(loaded),
                "unchanged_base_tensors": sorted(set(state) - set(loaded)),
            }
        self.model.cuda()

    def text_features(self, labels: list[str]):
        import torch

        inputs = self.processor(
            text=labels, padding="max_length", truncation=True,
            max_length=77, return_tensors="pt",
        )
        inputs = {key: value.cuda(non_blocking=True) for key, value in inputs.items()}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            values = self.model.get_text_features(**inputs)
        return torch.nn.functional.normalize(values.float(), dim=-1)

    def image_features(self, images: list[Any]):
        import torch

        inputs = self.processor(images=images, return_tensors="pt")
        inputs = {key: value.cuda(non_blocking=True) for key, value in inputs.items()}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            values = self.model.get_image_features(**inputs)
        return torch.nn.functional.normalize(values.float(), dim=-1)


def metrics(records: list[dict[str, Any]], predictions: list[str]) -> dict[str, Any]:
    result = {}
    for scope, flag in (("combined", None), ("imagenet", False), ("objectnet", True)):
        selected = [
            (row, prediction)
            for row, prediction in zip(records, predictions)
            if flag is None or row["objectnet"] is flag
        ]
        weighted_total = sum(row["response_weight"] for row, _ in selected)
        weighted_correct = sum(
            row["response_weight"] for row, prediction in selected if prediction == row["label"]
        )
        unique_correct = sum(prediction == row["label"] for row, prediction in selected)
        result[scope] = {
            "response_rows": weighted_total,
            "unique_images": len(selected),
            "response_weighted_accuracy_percent": round(100 * weighted_correct / weighted_total, 4),
            "unique_image_accuracy_percent": round(100 * unique_correct / len(selected), 4),
        }
    return result


def run_variant(
    variant: str,
    records: list[dict[str, Any]],
    labels: list[str],
    image_paths: dict[str, Path],
    batch_size: int,
) -> dict[str, Any]:
    import torch
    from PIL import Image

    print(f"Loading {variant}", flush=True)
    adapter = VariantAdapter(variant)
    text_features = adapter.text_features(labels)
    predictions = []
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for offset in range(0, len(records), batch_size):
        current = records[offset : offset + batch_size]
        images = []
        for row in current:
            with Image.open(image_paths[row["image"]]) as source:
                images.append(source.convert("RGB").copy())
        image_features = adapter.image_features(images)
        indices = (image_features @ text_features.T).argmax(dim=-1).cpu().tolist()
        predictions.extend(labels[index] for index in indices)
        processed = min(offset + batch_size, len(records))
        if processed % 500 < batch_size or processed == len(records):
            print(f"{variant}: {processed}/{len(records)} unique images", flush=True)
    result = {
        "variant": variant,
        "status": "completed_diagnostic_only",
        "metrics": metrics(records, predictions),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
        "overlay": adapter.overlay,
    }
    del text_features, adapter
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> int:
    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    selected = list(dict.fromkeys(args.variant or VARIANTS))
    mapping, records, labels, image_paths = preflight(selected)
    if args.preflight_only:
        print("Diagnostic preflight passed. No GPU evaluation started.")
        return 0
    if OUTPUT.is_file() and not args.force and set(selected) == set(VARIANTS):
        previous = json.loads(OUTPUT.read_text(encoding="utf-8"))
        if previous.get("status") == "completed_diagnostic_only":
            print(f"SKIP completed diagnostic: {OUTPUT}")
            return 0

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for MVT diagnostic")
    started_at = now()
    results = [run_variant(name, records, labels, image_paths, args.batch_size) for name in selected]
    output = {
        "status": "completed_diagnostic_only",
        "started_at": started_at,
        "completed_at": now(),
        "purpose": "TEXT_vs_SMOOTH_variant_diagnostic_not_official_acceptance",
        "preflight": mapping,
        "variants": results,
        "strict_official_acceptance": False,
        "reason": (
            "The approximately 0.91 model-card value is not bound to this deterministic "
            "evaluator and exact checkpoint revision."
        ),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)
    print(f"Wrote {OUTPUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
