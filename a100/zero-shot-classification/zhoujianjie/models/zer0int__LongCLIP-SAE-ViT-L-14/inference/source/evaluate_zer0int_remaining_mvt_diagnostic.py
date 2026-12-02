#!/usr/bin/env python3
"""Run deterministic ObjectNet MVT diagnostics for three zer0int checkpoints."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import evaluate_zer0int_gmp_mvt_diagnostic as mvt


ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = ROOT / "results/zer0int_remaining_mvt_diagnostic"
RELATIVE_TOLERANCE_PERCENT = 5.0
MODEL_SPECS = {
    "zer0int/LongCLIP-GmP-ViT-L-14": {
        "revision": "b476fa98520cd6af531f6b612443e72e41b6fb79",
        "published_reference_percent": 89.0,
        "reference_kind": "model-card approximate ImageNet/ObjectNet accuracy",
        "additional_variant_references_percent": {
            "GmP-classic": 89.38028365821281,
            "GmP-smooth": 89.55395195177211,
        },
        "reference_source": "models/zer0int/LongCLIP-GmP-ViT-L-14/README.md",
    },
    "zer0int/CLIP-SAE-ViT-L-14": {
        "revision": "acd29db306c3a1c81b9adb87292aa788ca2cb4dc",
        "published_reference_percent": 89.0,
        "reference_kind": "model-card approximate ImageNet/ObjectNet accuracy",
        "additional_variant_references_percent": {},
        "reference_source": "models/zer0int/CLIP-SAE-ViT-L-14/README.md",
    },
    "zer0int/LongCLIP-SAE-ViT-L-14": {
        "revision": "c3ff41c380556052e286df9c3cc034ee3b2b5b2b",
        "published_reference_percent": 90.2121947081,
        "reference_kind": "model-card result-chart MVT ImageNet/ObjectNet accuracy",
        "additional_variant_references_percent": {},
        "reference_source": (
            "https://cdn-uploads.huggingface.co/production/uploads/"
            "6490359a877fc29cb1b09451/HeMdxok8uKVA87BJqHpS9.png"
        ),
    },
}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def result_path(model_id: str) -> Path:
    return RESULT_ROOT.joinpath(*model_id.split("/"), "summary.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", action="append", choices=tuple(MODEL_SPECS))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def preflight(selected: list[str]):
    outer_zip = Path("/tmp/objectnet_mvt/flash_data_release_2023.zip")
    inner_zip = mvt.DATA_ROOT / "cropped_images.zip"
    records, labels, image_paths = mvt.dataset_records()
    mappings = []
    for model_id in selected:
        spec = MODEL_SPECS[model_id]
        model_dir = ROOT / "models" / model_id
        receipt = json.loads((model_dir / "download_receipt.json").read_text(encoding="utf-8"))
        if receipt.get("model_id") != model_id or receipt.get("revision") != spec["revision"]:
            raise RuntimeError(f"checkpoint receipt mismatch for {model_id}")
        weight = model_dir / "model.safetensors"
        if not weight.is_file():
            raise RuntimeError(f"checkpoint weight missing: {weight}")
        mappings.append({
            "model_id": model_id,
            "checkpoint": f"{model_id}@{spec['revision']}",
            "dataset": "ObjectNet MVT data_release_2023",
            "protocol": "publisher current deterministic global 50-label vocabulary",
            "metric": "response-row-weighted zero-shot accuracy",
            "published_reference_percent": spec["published_reference_percent"],
            "reference_kind": spec["reference_kind"],
            "additional_variant_references_percent": spec["additional_variant_references_percent"],
            "reference_source": spec["reference_source"],
            "same_checkpoint_same_protocol_reference": False,
            "scope": "user-authorized_relaxed_diagnostic_not_strict_official_acceptance",
        })
    report = {
        "generated_at": now(),
        "status": "PASS_DIAGNOSTIC",
        "strict_official_acceptance": False,
        "model_to_dataset_to_reference": mappings,
        "dataset": {
            "response_rows": sum(row["response_weight"] for row in records),
            "unique_evaluated_images": len(records),
            "archive_images": len(image_paths),
            "labels": len(labels),
        },
        "protocol_source": str(mvt.SOURCE_EVALUATOR.relative_to(ROOT)),
        "user_relaxed_relative_tolerance_percent": RELATIVE_TOLERANCE_PERCENT,
    }
    print("PREFLIGHT model-to-dataset-to-reference mapping", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report, records, labels, image_paths


class Adapter:
    def __init__(self, model_id: str):
        import torch
        from transformers import AutoModel, AutoProcessor

        model_dir = ROOT / "models" / model_id
        self.processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            model_dir,
            local_files_only=True,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        ).eval().cuda()
        self.context_length = int(self.model.config.text_config.max_position_embeddings)

    def text_features(self, labels: list[str]):
        import torch

        inputs = self.processor(
            text=labels,
            padding="max_length",
            truncation=True,
            max_length=self.context_length,
            return_tensors="pt",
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


def run_model(
    model_id: str,
    mapping: dict[str, Any],
    records: list[dict[str, Any]],
    labels: list[str],
    image_paths: dict[str, Path],
    batch_size: int,
) -> dict[str, Any]:
    import torch
    from PIL import Image

    started = time.monotonic()
    adapter = Adapter(model_id)
    text_features = adapter.text_features(labels)
    predictions = []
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
            print(f"{model_id}: {processed}/{len(records)} unique images", flush=True)

    measured = mvt.metrics(records, predictions)
    observed = measured["combined"]["response_weighted_accuracy_percent"]
    reference = float(mapping["published_reference_percent"])
    gap = observed - reference
    relative_gap = abs(gap) / reference * 100
    result = {
        "status": "completed_diagnostic_only",
        "model_id": model_id,
        "model_revision": MODEL_SPECS[model_id]["revision"],
        "model_to_dataset_to_reference": mapping,
        "metrics": measured,
        "published_reference_percent": reference,
        "absolute_gap_percentage_points": round(gap, 4),
        "relative_gap_percent": round(relative_gap, 4),
        "within_user_relaxed_5_percent_relative": relative_gap <= RELATIVE_TOLERANCE_PERCENT,
        "user_relaxed_acceptance": relative_gap <= RELATIVE_TOLERANCE_PERCENT,
        "strict_official_acceptance": False,
        "strict_exclusion_reason": (
            "The public value is approximate or variant-level and is not uniquely bound to "
            "the default Hugging Face checkpoint under this deterministic protocol."
        ),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
        "finished_at": now(),
    }
    del adapter, text_features
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> int:
    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    selected = list(dict.fromkeys(args.model_id or MODEL_SPECS))
    report, records, labels, image_paths = preflight(selected)
    if args.preflight_only:
        print("Diagnostic preflight passed. No GPU evaluation started.")
        return 0

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for MVT diagnostic")
    failed = []
    mapping_by_model = {row["model_id"]: row for row in report["model_to_dataset_to_reference"]}
    for model_id in selected:
        output = result_path(model_id)
        if output.is_file() and not args.force:
            previous = json.loads(output.read_text(encoding="utf-8"))
            if previous.get("status") == "completed_diagnostic_only":
                print(f"SKIP completed diagnostic: {model_id}", flush=True)
                continue
        try:
            result = run_model(
                model_id, mapping_by_model[model_id], records, labels, image_paths, args.batch_size
            )
        except Exception as error:
            result = {
                "status": "failed",
                "model_id": model_id,
                "strict_official_acceptance": False,
                "user_relaxed_acceptance": False,
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(limit=40),
                "finished_at": now(),
            }
            failed.append(model_id)
        atomic_json(output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    print(json.dumps({
        "status": "failed" if failed else "complete",
        "models": selected,
        "failures": failed,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        },
    }, ensure_ascii=False, indent=2), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
