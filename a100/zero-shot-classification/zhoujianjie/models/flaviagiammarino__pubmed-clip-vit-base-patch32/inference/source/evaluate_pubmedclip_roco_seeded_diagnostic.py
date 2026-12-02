#!/usr/bin/env python3
"""Seeded ROCO image-text matching diagnostic for PubMedCLIP ViT-B/32."""

from __future__ import annotations

import argparse
import io
import json
import platform
import random
import time
import traceback
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "flaviagiammarino/pubmed-clip-vit-base-patch32"
MODEL_REVISION = "26c0c67f6da303ad2a38909130bd35744ea93517"
MODEL_DIR = ROOT / "models" / MODEL_ID
DATASET_REPO = "eltorio/ROCO-radiology"
DATASET_REVISION = "de62692232af189f188f81bdbb02bc7123ee3e3e"
DATA_ROOT = Path("/tmp/pubmedclip_roco_radiology")
TRAIN_ROWS = 65_423
SAMPLE_ROWS = 10_000
DEFAULT_SEED = 20_260_908
REFERENCE_CODE = ROOT / "evaluation_audit/reference_code/PubMedCLIP/PubMedCLIP"
PAPER_TEXT = Path("/tmp/pubmedclip_eacl2023.txt")
OUTPUT = ROOT / "results/pubmedclip_roco_seeded_diagnostic/summary.json"
MANIFEST = ROOT / "results/pubmedclip_roco_seeded_diagnostic/sample_manifest.json"
OFFICIAL_REFERENCES = {8: 93.1, 16: 87.6, 32: 80.1}
RELATIVE_TOLERANCE_PERCENT = 5.0


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def dataset_layout(data_root: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    files = sorted((data_root / "data").glob("train-*.parquet"))
    expected = [f"train-{index:05d}-of-00026.parquet" for index in range(26)]
    if [path.name for path in files] != expected:
        raise RuntimeError(f"expected 26 ROCO train shards, found {[path.name for path in files]}")
    layout = []
    offset = 0
    for path in files:
        parquet = pq.ParquetFile(path)
        rows = parquet.metadata.num_rows
        names = set(parquet.schema_arrow.names)
        if not {"image", "image_id", "caption"}.issubset(names):
            raise RuntimeError(f"unexpected ROCO schema in {path.name}: {sorted(names)}")
        metadata = (
            data_root / ".cache/huggingface/download/data" / f"{path.name}.metadata"
        )
        if not metadata.is_file():
            raise RuntimeError(f"download metadata missing for {path.name}")
        metadata_lines = metadata.read_text(encoding="utf-8").splitlines()
        if not metadata_lines or metadata_lines[0] != DATASET_REVISION:
            raise RuntimeError(f"dataset revision mismatch for {path.name}")
        layout.append({
            "path": path,
            "start": offset,
            "rows": rows,
            "bytes": path.stat().st_size,
            "hub_blob": metadata_lines[1] if len(metadata_lines) > 1 else None,
        })
        offset += rows
    if offset != TRAIN_ROWS:
        raise RuntimeError(f"expected {TRAIN_ROWS} ROCO train rows, found {offset}")
    return layout


def preflight(data_root: Path, seed: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    receipt = json.loads((MODEL_DIR / "download_receipt.json").read_text(encoding="utf-8"))
    if receipt.get("model_id") != MODEL_ID or receipt.get("revision") != MODEL_REVISION:
        raise RuntimeError("PubMedCLIP checkpoint receipt mismatch")
    conversion = json.loads(
        (ROOT / "evaluation_audit/pubmedclip_checkpoint_conversion_evidence.json").read_text(
            encoding="utf-8"
        )
    )
    if conversion.get("status") != "passed" or conversion.get("maximum_absolute_error") != 0.0:
        raise RuntimeError("PubMedCLIP checkpoint conversion evidence is not exact")
    weight = MODEL_DIR / "pytorch_model.bin"
    if not (REFERENCE_CODE / "lib/dataset/ROCOdataset.py").is_file():
        raise RuntimeError("frozen PubMedCLIP reference code is missing")
    if not PAPER_TEXT.is_file() or "93.1%" not in PAPER_TEXT.read_text(encoding="utf-8"):
        raise RuntimeError("local paper text with Table 4 references is missing")
    layout = dataset_layout(data_root)
    selected = random.Random(seed).sample(range(TRAIN_ROWS), SAMPLE_ROWS)
    mapping = {
        "generated_at": now(),
        "status": "PASS_DIAGNOSTIC",
        "strict_official_acceptance": False,
        "model_to_dataset_to_reference": {
            "checkpoint": f"{MODEL_ID}@{MODEL_REVISION}",
            "checkpoint_conversion": (
                "author PubMedCLIP_ViT32.pth to Hugging Face conversion; all model tensors exact"
            ),
            "dataset": f"{DATASET_REPO}@{DATASET_REVISION} train",
            "dataset_note": "public mirror of the original ROCO radiology split",
            "sample_rows": SAMPLE_ROWS,
            "self_selected_seed": seed,
            "protocol": {
                "task": "within-batch image-to-text nearest-neighbor matching",
                "neighbors": 1,
                "distance": "cosine on L2-normalized image/text embeddings",
                "batch_sizes": list(OFFICIAL_REFERENCES),
                "caption": "NFKD normalization and first 77 characters, matching frozen dataset code",
                "image_preprocessing": (
                    "frozen repository test transform: resize shorter side to 285, center crop 250, "
                    "ImageNet mean/std"
                ),
                "hf_250_adapter": (
                    "interpolate_pos_encoding=True; the 250px input still produces the checkpoint's "
                    "native 7x7 patch grid and was verified elementwise against the author OpenAI "
                    "CLIP checkpoint (maximum absolute feature error 0.0)"
                ),
                "metric": "overall matching accuracy",
            },
            "paper_table4_references_percent": OFFICIAL_REFERENCES,
            "reference_gap": "paper does not publish the sampled 10,000 rows or its sampling seed",
            "scope": "user-authorized_relaxed_diagnostic_not_strict_official_acceptance",
        },
        "dataset": {
            "train_rows": sum(row["rows"] for row in layout),
            "shards": len(layout),
            "bytes": sum(row["bytes"] for row in layout),
            "all_hub_revision_metadata_verified": True,
        },
        "user_relaxed_relative_tolerance_percent": RELATIVE_TOLERANCE_PERCENT,
    }
    print("PREFLIGHT model-to-dataset-to-reference mapping", flush=True)
    print(json.dumps(mapping, ensure_ascii=False, indent=2), flush=True)
    return mapping, layout


class Adapter:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoProcessor
        from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor

        self.processor = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            MODEL_DIR,
            local_files_only=True,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        ).eval().cuda()
        self.image_transform = Compose([
            Resize(285),
            CenterCrop((250, 250)),
            ToTensor(),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def features(self, images: list[Any], captions: list[str]):
        import torch

        pixels = torch.stack([self.image_transform(image) for image in images]).cuda(
            non_blocking=True
        )
        normalized_captions = [unicodedata.normalize("NFKD", value)[:77] for value in captions]
        tokens = self.processor.tokenizer(
            normalized_captions,
            padding="max_length",
            truncation=True,
            max_length=77,
            return_tensors="pt",
        )
        tokens = {key: value.cuda(non_blocking=True) for key, value in tokens.items()}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            # The author's fixed 250px preprocessing still yields ViT-B/32's native
            # 7x7 patch grid. This flag bypasses HF's nominal 224px size guard; its
            # features are elementwise identical to the original OpenAI CLIP model.
            image_features = self.model.get_image_features(
                pixel_values=pixels,
                interpolate_pos_encoding=True,
            )
            text_features = self.model.get_text_features(**tokens)
        return (
            torch.nn.functional.normalize(image_features.float(), dim=-1).cpu(),
            torch.nn.functional.normalize(text_features.float(), dim=-1).cpu(),
        )


def extract_embeddings(
    layout: list[dict[str, Any]], selected: list[int], batch_size: int
):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from PIL import Image

    adapter = Adapter()
    dimension = int(adapter.model.config.projection_dim)
    image_features = torch.empty((SAMPLE_ROWS, dimension), dtype=torch.float32)
    text_features = torch.empty((SAMPLE_ROWS, dimension), dtype=torch.float32)
    manifest_rows: list[dict[str, Any] | None] = [None] * SAMPLE_ROWS
    positions = {global_index: position for position, global_index in enumerate(selected)}
    completed = 0
    for shard in layout:
        start = shard["start"]
        end = start + shard["rows"]
        globals_in_shard = [value for value in selected if start <= value < end]
        if not globals_in_shard:
            continue
        local_indices = [value - start for value in globals_in_shard]
        table = pq.read_table(shard["path"], columns=["image", "image_id", "caption"])
        subset = table.take(pa.array(local_indices, type=pa.int64())).to_pylist()
        del table
        for offset in range(0, len(subset), batch_size):
            rows = subset[offset : offset + batch_size]
            images = []
            captions = []
            for row in rows:
                payload = row["image"].get("bytes")
                if payload is None:
                    raise RuntimeError(f"ROCO image bytes missing for {row['image_id']}")
                with Image.open(io.BytesIO(payload)) as source:
                    images.append(source.convert("RGB").copy())
                captions.append(row["caption"])
            image_batch, text_batch = adapter.features(images, captions)
            for local_offset, (global_index, row) in enumerate(
                zip(globals_in_shard[offset : offset + len(rows)], rows)
            ):
                position = positions[global_index]
                image_features[position] = image_batch[local_offset]
                text_features[position] = text_batch[local_offset]
                manifest_rows[position] = {
                    "sample_position": position,
                    "global_train_index": global_index,
                    "image_id": row["image_id"],
                }
            completed += len(rows)
            if completed % 500 < len(rows) or completed == SAMPLE_ROWS:
                print(f"PubMedCLIP embeddings {completed}/{SAMPLE_ROWS}", flush=True)
    if completed != SAMPLE_ROWS or any(row is None for row in manifest_rows):
        raise RuntimeError(f"incomplete seeded extraction: {completed}/{SAMPLE_ROWS}")
    return image_features, text_features, manifest_rows


def evaluate(image_features, text_features) -> dict[str, Any]:
    import torch

    results = {}
    for batch_size, reference in OFFICIAL_REFERENCES.items():
        correct = 0
        for offset in range(0, SAMPLE_ROWS, batch_size):
            end = min(offset + batch_size, SAMPLE_ROWS)
            similarities = image_features[offset:end] @ text_features[offset:end].T
            predictions = similarities.argmax(dim=1)
            correct += int((predictions == torch.arange(end - offset)).sum().item())
        measured = round(100 * correct / SAMPLE_ROWS, 4)
        gap = measured - reference
        relative_gap = abs(gap) / reference * 100
        results[str(batch_size)] = {
            "correct": correct,
            "sample_rows": SAMPLE_ROWS,
            "measured_accuracy_percent": measured,
            "paper_accuracy_percent": reference,
            "absolute_gap_percentage_points": round(gap, 4),
            "relative_gap_percent": round(relative_gap, 4),
            "within_user_relaxed_5_percent_relative": (
                relative_gap <= RELATIVE_TOLERANCE_PERCENT
            ),
        }
    return results


def main() -> int:
    args = parse_args()
    if args.embedding_batch_size < 1:
        raise SystemExit("--embedding-batch-size must be positive")
    mapping, layout = preflight(args.data_root, args.seed)
    if args.preflight_only:
        print("Diagnostic preflight passed. No GPU evaluation started.")
        return 0
    if OUTPUT.is_file() and not args.force:
        previous = json.loads(OUTPUT.read_text(encoding="utf-8"))
        if previous.get("status") == "completed_diagnostic_only" and previous.get("seed") == args.seed:
            print(f"SKIP completed diagnostic: {OUTPUT}")
            return 0

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for PubMedCLIP diagnostic")
    result = {
        "status": "running",
        "model_id": MODEL_ID,
        "seed": args.seed,
        "started_at": now(),
        "preflight": mapping,
        "strict_official_acceptance": False,
    }
    atomic_json(OUTPUT, result)
    started = time.monotonic()
    try:
        selected = random.Random(args.seed).sample(range(TRAIN_ROWS), SAMPLE_ROWS)
        image_features, text_features, manifest_rows = extract_embeddings(
            layout, selected, args.embedding_batch_size
        )
        manifest = {
            "dataset": f"{DATASET_REPO}@{DATASET_REVISION}",
            "split": "train",
            "seed": args.seed,
            "sample_rows": SAMPLE_ROWS,
            "rows": manifest_rows,
        }
        atomic_json(MANIFEST, manifest)
        metrics = evaluate(image_features, text_features)
        relaxed = all(
            row["within_user_relaxed_5_percent_relative"] for row in metrics.values()
        )
        result.update({
            "status": "completed_diagnostic_only",
            "metrics_by_candidate_batch_size": metrics,
            "sample_manifest": str(MANIFEST.relative_to(ROOT)),
            "user_relaxed_acceptance": relaxed,
            "strict_official_acceptance": False,
            "strict_exclusion_reason": (
                "The paper did not publish its randomly selected 10,000-row manifest or seed; "
                "this run uses a self-selected deterministic seed."
            ),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "transformers": __import__("transformers").__version__,
                "pyarrow": __import__("pyarrow").__version__,
                "cuda_runtime": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0),
            },
        })
    except Exception as error:
        result.update({
            "status": "failed",
            "user_relaxed_acceptance": False,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(limit=40),
        })
    result["finished_at"] = now()
    atomic_json(OUTPUT, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0 if result.get("status") == "completed_diagnostic_only" else 1


if __name__ == "__main__":
    raise SystemExit(main())
