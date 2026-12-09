#!/usr/bin/env python3
"""Strict streaming ImageNet-1K KNN evaluation for TIPSv2 and ALIGN.

The ImageNet JPEG payloads remain inside their Parquet shards. Images are
decoded only for the current inference batch; no extracted image tree is
created. Normalized model features are stored as resumable float32 memmaps.
"""

from __future__ import annotations
from shared.dataset_paths import dataset_metadata_root

import argparse
import gc
import io
import json
import os
import platform
import shutil
import subprocess
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
TRAIN_ROOT = Path("/tmp/imagenet1k_train_hf")
VAL_ROOT = ROOT / "datasets/evaluation/imagenet1k_val_hf"
CACHE_ROOT = Path("/tmp/imagenet_knn_official_features")
RESULT_ROOT = ROOT / "results/imagenet_knn_official"
PREFLIGHT_PATH = ROOT / "evaluation_audit/imagenet_knn_official_preflight.json"
DATASET_REPO = "ILSVRC/imagenet-1k"
DATASET_REVISION = "49e2ee26f3810fb5a7536bbf732a7b07389a47b5"
TRAIN_ROWS = 1_281_167
VAL_ROWS = 50_000
NUM_CLASSES = 1_000
TIPS_REPO_COMMIT = "bf10a73765b048edfbfcdf1f7e6ca8292542baae"
COYO_ALIGN_REPO_COMMIT = "8cea82e5381b7c4806967746473c6053b6817905"
DINO_EVALUATOR_COMMIT = "81b2b6419385a321287de91e00282ef7cbd26f94"
TIPS_PYTHON = Path("/home/dell/anaconda3/envs/UMind_agent/bin/python")
ALIGN_PYTHON = Path("/home/dell/anaconda3/envs/hengxiang_stage2_clean/bin/python")


MODEL_SPECS: dict[str, dict[str, Any]] = {
    "google/tipsv2-b14": {
        "revision": "ed1e4dc6b74bf3935ae099e9d5eb30fa96528454",
        "family": "tipsv2",
        "dimension": 768,
        "batch_size": 128,
        "neighbors": 20,
        "temperature": 0.07,
        "official_top1_percent": 79.8,
        "python": TIPS_PYTHON,
    },
    "google/tipsv2-l14": {
        "revision": "52847a71eb02a3082c370fbcd98cd799687bd4d0",
        "family": "tipsv2",
        "dimension": 1024,
        "batch_size": 64,
        "neighbors": 20,
        "temperature": 0.07,
        "official_top1_percent": 82.5,
        "python": TIPS_PYTHON,
    },
    "google/tipsv2-g14": {
        "revision": "3b894860ec66202924d6938cfc6c4a7b780e19e1",
        "family": "tipsv2",
        "dimension": 1536,
        "batch_size": 24,
        "neighbors": 20,
        "temperature": 0.07,
        "official_top1_percent": 83.7,
        "python": TIPS_PYTHON,
    },
    "kakaobrain/align-base": {
        "revision": "e96a37facc7b1f59090ece82293226b817afd6ba",
        "family": "align",
        "dimension": 640,
        "batch_size": 16,
        "neighbors": 1,
        "temperature": None,
        "official_top1_percent": 68.6,
        "python": ALIGN_PYTHON,
    },
}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", action="append", choices=tuple(MODEL_SPECS))
    parser.add_argument("--train-root", type=Path, default=TRAIN_ROOT)
    parser.add_argument("--val-root", type=Path, default=VAL_ROOT)
    parser.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    parser.add_argument("--batch-size", type=int, help="override the per-model image batch size")
    parser.add_argument("--decode-workers", type=int, default=24)
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--force-features", action="store_true")
    parser.add_argument("--force-result", action="store_true")
    parser.add_argument("--worker-model-id", choices=tuple(MODEL_SPECS), help=argparse.SUPPRESS)
    return parser.parse_args()


def expected_names(split: str) -> list[str]:
    count = 294 if split == "train" else 14
    return [f"{split}-{index:05d}-of-{count:05d}.parquet" for index in range(count)]


def tree_manifest(root: Path) -> dict[str, Any]:
    path = dataset_metadata_root(root) / ".cache/huggingface/trees" / f"{DATASET_REVISION}.json"
    if not path.is_file():
        raise RuntimeError(f"dataset tree manifest missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def verify_split(root: Path, split: str, expected_rows: int) -> dict[str, Any]:
    import pyarrow.parquet as pq

    names = expected_names(split)
    data_dir = root / "data"
    shards = sorted(data_dir.glob(f"{split}-*.parquet"))
    if [path.name for path in shards] != names:
        raise RuntimeError(
            f"{split} split mismatch: expected {len(names)} exact Parquet shards, "
            f"found {len(shards)}"
        )
    tree = tree_manifest(root).get("files", {})
    rows = 0
    label_counts = [0] * NUM_CLASSES
    schemas: set[str] = set()
    records: list[dict[str, Any]] = []
    for index, path in enumerate(shards, start=1):
        relative = f"data/{path.name}"
        tree_row = tree.get(relative, {})
        metadata_path = dataset_metadata_root(root) / ".cache/huggingface/download/data" / f"{path.name}.metadata"
        metadata = metadata_path.read_text(encoding="utf-8").splitlines() if metadata_path.is_file() else []
        if len(metadata) < 1 or metadata[0] != DATASET_REVISION:
            raise RuntimeError(f"missing or mismatched download metadata: {path}")
        size = path.stat().st_size
        if tree_row.get("lfs_size") != size:
            raise RuntimeError(f"Hub tree size metadata mismatch: {path}")
        parquet = pq.ParquetFile(path)
        shard_rows = parquet.metadata.num_rows
        rows += shard_rows
        schemas.add(str(parquet.schema_arrow))
        for batch in parquet.iter_batches(batch_size=65_536, columns=["label"]):
            for label in batch.column(0).to_pylist():
                if not isinstance(label, int) or not 0 <= label < NUM_CLASSES:
                    raise RuntimeError(f"invalid ImageNet label {label!r} in {path}")
                label_counts[label] += 1
        record = {
            "name": path.name,
            "bytes": size,
            "rows": shard_rows,
            
        }
        records.append(record)
    if rows != expected_rows:
        raise RuntimeError(f"{split} row count mismatch: expected {expected_rows}, found {rows}")
    if len(schemas) != 1:
        raise RuntimeError(f"{split} Parquet shard schemas are not identical")
    if any(count == 0 for count in label_counts):
        raise RuntimeError(f"{split} does not contain all {NUM_CLASSES} labels")
    if split == "validation" and any(count != 50 for count in label_counts):
        raise RuntimeError("ImageNet validation must contain exactly 50 images per class")
    return {
        "root": str(root),
        "repo": DATASET_REPO,
        "revision": DATASET_REVISION,
        "split": "validation" if split == "validation" else split,
        "rows": rows,
        "class_count": sum(count > 0 for count in label_counts),
        "bytes": sum(record["bytes"] for record in records),
        "shards": records,
    }


def git_head(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def model_receipt(model_id: str) -> dict[str, Any]:
    path = ROOT / "models" / model_id / "download_receipt.json"
    if not path.is_file():
        raise RuntimeError(f"model receipt missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def verify_model_checkout(model_id: str) -> dict[str, Any]:
    spec = MODEL_SPECS[model_id]
    model_dir = ROOT / "models" / model_id
    receipt = model_receipt(model_id)
    if receipt.get("model_id") != model_id or receipt.get("revision") != spec["revision"]:
        raise RuntimeError(f"checkpoint receipt mismatch: {model_id}")
    records = []
    for name in receipt.get("files", []):
        path = model_dir / name
        metadata_path = model_dir / ".cache/huggingface/download" / f"{name}.metadata"
        if not path.is_file() or not metadata_path.is_file():
            raise RuntimeError(f"checkpoint file or metadata missing: {path}")
        metadata = metadata_path.read_text(encoding="utf-8").splitlines()
        if not metadata or metadata[0] != spec["revision"]:
            raise RuntimeError(f"checkpoint file revision mismatch: {path}")
        records.append({"name": name, "bytes": path.stat().st_size})
    return {"model_id": model_id, "revision": spec["revision"], "files": records}


def mapping_for(model_id: str) -> dict[str, Any]:
    spec = MODEL_SPECS[model_id]
    if spec["family"] == "tipsv2":
        protocol = {
            "train_split": "ImageNet-1K TRAIN reference bank",
            "query_split": "ImageNet-1K VAL",
            "image_preprocessing": "bicubic resize shorter side to 256, center crop 224, RGB ToTensor [0,1]",
            "global_embedding": "first/noisy-caption CLS token",
            "feature_normalization": "L2 float32",
            "neighbors": 20,
            "vote": "softmax(cosine_similarity / 0.07), summed per class",
            "metric": "top-1 accuracy percent",
        }
        source = "TIPSv2 Table 15; delegated TIPS Appendix A.4.2; DINOv2 frozen KNN evaluator"
    else:
        protocol = {
            "train_split": "ImageNet-1K TRAIN reference bank",
            "query_split": "ImageNet-1K validation",
            "image_preprocessing": "official AlignProcessor: resize 346x346, center crop 289, rescale to [-1,1]",
            "feature_normalization": "L2 float32",
            "neighbors": 1,
            "vote": "label of exact maximum cosine-similarity training embedding",
            "metric": "top-1 accuracy percent",
        }
        source = "COYO-ALIGN official README and evaluate/eval_knn.py"
    return {
        "checkpoint": f"{model_id}@{spec['revision']}",
        "dataset": f"{DATASET_REPO}@{DATASET_REVISION}",
        "protocol": protocol,
        "official_top1_percent": spec["official_top1_percent"],
        "reference_source": source,
    }


def run_preflight(
    requested: list[str], train_root: Path, val_root: Path, cache_root: Path) -> dict[str, Any]:
    errors: list[str] = []
    checks: dict[str, bool] = {}
    verified_models: dict[str, Any] = {}
    mappings = [mapping_for(model_id) for model_id in requested]
    print(json.dumps({"model_to_dataset_to_reference": mappings}, indent=2), flush=True)

    for model_id in requested:
        try:
            verified_models[model_id] = verify_model_checkout(model_id)
            checks[f"{model_id}:checkpoint_revision"] = True
            checks[f"{model_id}:checkpoint_files_verified"] = True
        except Exception as error:
            checks[f"{model_id}:checkpoint_revision"] = False
            checks[f"{model_id}:checkpoint_files_verified"] = False
            errors.append(f"{model_id}: {error}")

    try:
        train = verify_split(train_root, "train", TRAIN_ROWS)
        checks["official_train_split_verified"] = True
    except Exception as error:
        train = {"root": str(train_root), "error": str(error)}
        checks["official_train_split_verified"] = False
        errors.append(str(error))
    try:
        validation = verify_split(val_root, "validation", VAL_ROWS)
        checks["official_validation_split_verified"] = True
    except Exception as error:
        validation = {"root": str(val_root), "error": str(error)}
        checks["official_validation_split_verified"] = False
        errors.append(str(error))

    tips_repo = ROOT / "evaluation_audit/reference_code/tips"
    align_repo = ROOT / "evaluation_audit/reference_code/coyo-align"
    conversion_path = ROOT / "evaluation_audit/kakao_align_checkpoint_conversion_evidence.json"
    try:
        conversion = json.loads(conversion_path.read_text(encoding="utf-8"))
        checks.update({
            "tips_reference_repo_commit": git_head(tips_repo) == TIPS_REPO_COMMIT,
            "align_reference_repo_commit": git_head(align_repo) == COYO_ALIGN_REPO_COMMIT,
            "tips_protocol_papers_present": all(
                (ROOT / relative).is_file()
                for relative in (
                    "evaluation_audit/reference_evidence/tipsv2/TIPSv2_CVPR2026_arXiv_2604.12012.pdf",
                    "evaluation_audit/reference_evidence/tipsv2/TIPS_ICLR2025_arXiv_2410.16512.pdf",
                )
            ),
            "align_checkpoint_exact_lossless_conversion": (
                conversion.get("verdict") == "exact_lossless_conversion"
                and conversion.get("converted_target", {}).get("revision")
                == MODEL_SPECS["kakaobrain/align-base"]["revision"]
            ),
            "official_metric_code_present": (
                (align_repo / "evaluate/eval_knn.py").is_file()
                and (tips_repo / "README.md").is_file()
            ),
        })
    except Exception as error:
        errors.append(f"reference evidence: {error}")

    required_bytes = sum(
        (TRAIN_ROWS + VAL_ROWS) * (4 * MODEL_SPECS[model_id]["dimension"] + 8)
        for model_id in requested
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(cache_root).free
    checks["feature_cache_space_available"] = free_bytes >= required_bytes + 5 * 1024**3

    failed_checks = [name for name, passed in checks.items() if not passed]
    errors.extend(f"failed check: {name}" for name in failed_checks)
    report = {
        "generated_at": now(),
        "status": "passed" if not errors else "hard_failure_before_gpu",
        "model_to_dataset_to_reference": mappings,
        "checks": checks,
        "dataset": {"train": train, "validation": validation},
        "models": verified_models,
        "streaming_storage": {
            "parquet_images_extracted_to_disk": False,
            "jpeg_decode": "in-memory, current batch only",
            "feature_cache_root": str(cache_root),
            "required_feature_cache_bytes": required_bytes,
            "free_bytes_before_evaluation": free_bytes,
        },
        "frozen_reference_code": {
            "tips_commit": TIPS_REPO_COMMIT,
            "coyo_align_commit": COYO_ALIGN_REPO_COMMIT,
            "dinov2_knn_evaluator_commit": DINO_EVALUATOR_COMMIT,
        },
        "errors": errors,
    }
    atomic_json(PREFLIGHT_PATH, report)
    print(f"PREFLIGHT {report['status']}", flush=True)
    if errors:
        raise RuntimeError("strict preflight failed before GPU: " + "; ".join(errors))
    return report


def split_layout(root: Path, split: str) -> list[tuple[Path, int, int]]:
    import pyarrow.parquet as pq

    result = []
    offset = 0
    for path in sorted((root / "data").glob(f"{split}-*.parquet")):
        rows = pq.ParquetFile(path).metadata.num_rows
        result.append((path, offset, rows))
        offset += rows
    return result


def cache_paths(cache_root: Path, model_id: str, split: str) -> dict[str, Path]:
    directory = cache_root.joinpath(*model_id.split("/"))
    return {
        "directory": directory,
        "features": directory / f"{split}_features.f32",
        "labels": directory / f"{split}_labels.i64",
        "progress": directory / f"{split}_progress.json",
    }


def cache_signature(model_id: str, split: str, rows: int) -> dict[str, Any]:
    spec = MODEL_SPECS[model_id]
    preprocessing = (
        "resize_shorter_256_bicubic_center_crop_224_rgb_tensor_0_1"
        if spec["family"] == "tipsv2"
        else "AlignProcessor_resize_346_square_center_crop_289_rescale_minus1_plus1"
    )
    return {
        "format_version": 1,
        "model_id": model_id,
        "model_revision": spec["revision"],
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "split": split,
        "rows": rows,
        "dimension": spec["dimension"],
        "feature_dtype": "float32_l2_normalized",
        "label_dtype": "int64",
        "preprocessing": preprocessing,
        "embedding": "first_cls_token" if spec["family"] == "tipsv2" else "image_projection",
    }


def open_cache(
    cache_root: Path, model_id: str, split: str, rows: int, force: bool
):
    import numpy as np

    paths = cache_paths(cache_root, model_id, split)
    paths["directory"].mkdir(parents=True, exist_ok=True)
    signature = cache_signature(model_id, split, rows)
    expected_feature_bytes = rows * signature["dimension"] * 4
    expected_label_bytes = rows * 8
    reset = force or not paths["progress"].is_file()
    if not reset:
        progress = json.loads(paths["progress"].read_text(encoding="utf-8"))
        reset = any(progress.get(key) != value for key, value in signature.items())
        reset = reset or not paths["features"].is_file() or not paths["labels"].is_file()
        reset = reset or paths["features"].stat().st_size != expected_feature_bytes
        reset = reset or paths["labels"].stat().st_size != expected_label_bytes
    if reset:
        features = np.memmap(
            paths["features"], mode="w+", dtype=np.float32,
            shape=(rows, signature["dimension"]),
        )
        labels = np.memmap(paths["labels"], mode="w+", dtype=np.int64, shape=(rows,))
        progress = {**signature, "completed_shards": [], "updated_at": now()}
        features.flush()
        labels.flush()
        atomic_json(paths["progress"], progress)
    else:
        features = np.memmap(
            paths["features"], mode="r+", dtype=np.float32,
            shape=(rows, signature["dimension"]),
        )
        labels = np.memmap(paths["labels"], mode="r+", dtype=np.int64, shape=(rows,))
    return paths, features, labels, progress


def decode_rgb(image_record: dict[str, Any]):
    from PIL import Image

    payload = image_record.get("bytes")
    if payload is None:
        raise RuntimeError(f"Parquet image has no embedded bytes: {image_record.get('path')}")
    with Image.open(io.BytesIO(payload)) as image:
        return image.convert("RGB").copy()


def tips_transform() -> Callable[[Any], Any]:
    from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Resize, ToTensor

    return Compose([
        Resize(256, interpolation=InterpolationMode.BICUBIC, antialias=True),
        CenterCrop(224),
        ToTensor(),
    ])


def decode_and_transform_tips(image_record: dict[str, Any], transform: Callable[[Any], Any]):
    return transform(decode_rgb(image_record))


def load_model(model_id: str):
    import torch

    model_dir = ROOT / "models" / model_id
    spec = MODEL_SPECS[model_id]
    if spec["family"] == "tipsv2":
        from transformers import AutoModel, PreTrainedModel

        # Transformers' generic legacy loader rewrites every ``gamma`` key to
        # ``weight``. TIPS legitimately names its LayerScale parameter gamma,
        # so that rewrite would drop exact checkpoint tensors and leave meta
        # parameters behind. Disable only that rewrite while loading TIPS.
        original_key_fix = PreTrainedModel.__dict__["_fix_state_dict_key_on_load"]
        PreTrainedModel._fix_state_dict_key_on_load = staticmethod(lambda key: key)
        try:
            model, loading = AutoModel.from_pretrained(
                model_dir,
                local_files_only=True,
                trust_remote_code=True,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
                output_loading_info=True,
            )
        finally:
            PreTrainedModel._fix_state_dict_key_on_load = original_key_fix
        loading_errors = {
            key: loading.get(key, [])
            for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
            if loading.get(key)
        }
        if loading_errors:
            raise RuntimeError(f"TIPS checkpoint did not load exactly: {loading_errors}")
        model = model.eval().cuda()
        return model, tips_transform(), "FP16 model inference; normalized features persisted FP32"
    from transformers import AlignModel, AlignProcessor

    processor = AlignProcessor.from_pretrained(model_dir, local_files_only=True)
    model = AlignModel.from_pretrained(model_dir, local_files_only=True).eval().cuda()
    return model, processor, "FP32 model inference and normalized features"


def encode_batch(model_id: str, model: Any, preprocessor: Any, images: list[Any]):
    import torch

    with torch.inference_mode():
        if MODEL_SPECS[model_id]["family"] == "tipsv2":
            pixel_values = torch.stack(images).cuda(non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                features = model.encode_image(pixel_values).cls_token[:, 0, :]
        else:
            pixel_values = preprocessor(images=images, return_tensors="pt")["pixel_values"]
            features = model.get_image_features(pixel_values=pixel_values.cuda(non_blocking=True))
        normalized = torch.nn.functional.normalize(features.float(), dim=-1)
    return normalized.cpu().numpy()


def extract_split(
    model_id: str,
    model: Any,
    preprocessor: Any,
    root: Path,
    split: str,
    cache_root: Path,
    batch_size: int,
    decode_workers: int,
    force: bool,
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    rows = TRAIN_ROWS if split == "train" else VAL_ROWS
    paths, features, labels, progress = open_cache(cache_root, model_id, split, rows, force)
    completed = set(progress["completed_shards"])
    completed_at_start = set(completed)
    layout = split_layout(root, split)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=decode_workers) as executor:
        for shard_index, (path, shard_offset, shard_rows) in enumerate(layout, start=1):
            if path.name in completed:
                print(f"{model_id} {split} shard {shard_index}/{len(layout)} cached", flush=True)
                continue
            parquet = pq.ParquetFile(path)
            written = 0
            for batch in parquet.iter_batches(batch_size=batch_size, columns=["image", "label"]):
                image_records = batch.column(0).to_pylist()
                batch_labels = batch.column(1).to_numpy(zero_copy_only=False)
                if MODEL_SPECS[model_id]["family"] == "tipsv2":
                    images = list(
                        executor.map(
                            decode_and_transform_tips,
                            image_records,
                            (preprocessor for _ in image_records),
                        )
                    )
                else:
                    images = list(executor.map(decode_rgb, image_records))
                batch_features = encode_batch(model_id, model, preprocessor, images)
                end = shard_offset + written + len(batch_features)
                features[shard_offset + written:end] = batch_features
                labels[shard_offset + written:end] = batch_labels
                written += len(batch_features)
                del images, image_records, batch_features
            if written != shard_rows:
                raise RuntimeError(f"short shard read for {path}: expected {shard_rows}, got {written}")
            features.flush()
            labels.flush()
            completed.add(path.name)
            progress.update(completed_shards=sorted(completed), updated_at=now())
            atomic_json(paths["progress"], progress)
            total_done = sum(rows_ for path_, _, rows_ in layout if path_.name in completed)
            elapsed = time.perf_counter() - started
            run_done = sum(
                rows_ for path_, _, rows_ in layout
                if path_.name in completed and path_.name not in completed_at_start
            )
            rate = run_done / elapsed if elapsed else 0.0
            print(
                f"{model_id} {split} shard {shard_index}/{len(layout)} complete "
                f"({total_done}/{rows}, {rate:.2f} images/s)", flush=True,
            )
    return {
        "features": str(paths["features"]),
        "labels": str(paths["labels"]),
        "progress": str(paths["progress"]),
        "rows": rows,
        "dimension": MODEL_SPECS[model_id]["dimension"],
        "complete": len(completed) == len(layout),
    }


def exact_knn(model_id: str, cache_root: Path, query_batch_size: int) -> tuple[float, int]:
    import numpy as np
    import torch

    spec = MODEL_SPECS[model_id]
    dimension = spec["dimension"]
    train_paths = cache_paths(cache_root, model_id, "train")
    val_paths = cache_paths(cache_root, model_id, "validation")
    train_np = np.memmap(train_paths["features"], mode="r", dtype=np.float32, shape=(TRAIN_ROWS, dimension))
    train_labels_np = np.memmap(train_paths["labels"], mode="r", dtype=np.int64, shape=(TRAIN_ROWS,))
    val_np = np.memmap(val_paths["features"], mode="r", dtype=np.float32, shape=(VAL_ROWS, dimension))
    val_labels = np.memmap(val_paths["labels"], mode="r", dtype=np.int64, shape=(VAL_ROWS,))
    train = torch.from_numpy(train_np).cuda()
    train_labels = torch.from_numpy(train_labels_np).cuda()
    correct = 0
    for offset in range(0, VAL_ROWS, query_batch_size):
        end = min(offset + query_batch_size, VAL_ROWS)
        query = torch.from_numpy(np.asarray(val_np[offset:end])).cuda()
        similarities = query @ train.T
        values, indices = similarities.topk(spec["neighbors"], dim=1, largest=True, sorted=True)
        neighbor_labels = train_labels[indices]
        if spec["family"] == "tipsv2":
            weights = torch.softmax(values / spec["temperature"], dim=1)
            votes = torch.zeros((end - offset, NUM_CLASSES), dtype=torch.float32, device="cuda")
            votes.scatter_add_(1, neighbor_labels, weights)
            predictions = votes.argmax(dim=1)
        else:
            predictions = neighbor_labels[:, 0]
        targets = torch.from_numpy(np.asarray(val_labels[offset:end])).cuda()
        correct += int((predictions == targets).sum().item())
        if end % 1_000 == 0 or end == VAL_ROWS:
            print(f"{model_id} exact KNN {end}/{VAL_ROWS}", flush=True)
        del query, similarities, values, indices, neighbor_labels, predictions, targets
    return round(100.0 * correct / VAL_ROWS, 4), correct


def result_path(model_id: str) -> Path:
    return RESULT_ROOT.joinpath(*model_id.split("/"), "summary.json")


def run_worker(args: argparse.Namespace) -> int:
    import torch

    model_id = args.worker_model_id
    spec = MODEL_SPECS[model_id]
    output = result_path(model_id)
    result: dict[str, Any] = {
        "status": "running",
        "purpose": "same_checkpoint_same_dataset_same_protocol_official_metric_acceptance",
        "model_to_dataset_to_reference": mapping_for(model_id),
        "streaming_parquet": True,
        "started_at": now(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, result)
    try:
        os.environ.update({
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HOME": str(ROOT / ".hf_runtime_cache"),
        })
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        model, preprocessor, precision = load_model(model_id)
        batch_size = args.batch_size or spec["batch_size"]
        train_cache = extract_split(
            model_id, model, preprocessor, args.train_root, "train", args.cache_root,
            batch_size, args.decode_workers, args.force_features,
        )
        val_cache = extract_split(
            model_id, model, preprocessor, args.val_root, "validation", args.cache_root,
            batch_size, args.decode_workers, args.force_features,
        )
        extraction_peak_mb = torch.cuda.max_memory_allocated() / 1024**2
        del model, preprocessor
        gc.collect()
        torch.cuda.empty_cache()
        top1, correct = exact_knn(model_id, args.cache_root, args.query_batch_size)
        elapsed = time.perf_counter() - started
        reference = float(spec["official_top1_percent"])
        gap = top1 - reference
        relative_gap = abs(gap) / reference * 100.0
        result.update({
            "status": "passed",
            "model_id": model_id,
            "model_revision": spec["revision"],
            "dataset_repo": DATASET_REPO,
            "dataset_revision": DATASET_REVISION,
            "train_rows": TRAIN_ROWS,
            "validation_rows": VAL_ROWS,
            "correct": correct,
            "top1_percent": top1,
            "official_top1_percent": reference,
            "absolute_gap_percentage_points": round(gap, 4),
            "relative_gap_percent": round(relative_gap, 4),
            "within_5_percent_relative": relative_gap <= 5.0,
            "official_metric_accepted": relative_gap <= 5.0,
            "precision": precision,
            "cache": {"train": train_cache, "validation": val_cache},
            "elapsed_seconds": round(elapsed, 3),
            "feature_extraction_peak_gpu_memory_mb": round(extraction_peak_mb, 2),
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
        result.update(
            status="failed",
            error_type=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc(limit=40),
        )
    finally:
        result["finished_at"] = now()
        atomic_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0 if result.get("status") == "passed" and result.get("official_metric_accepted") else 1


def main() -> int:
    args = parse_args()
    if args.worker_model_id:
        return run_worker(args)
    requested = list(args.model_id or MODEL_SPECS)
    run_preflight(requested, args.train_root, args.val_root, args.cache_root)
    if args.preflight_only:
        return 0
    failures = []
    for model_id in requested:
        existing = result_path(model_id)
        if existing.is_file() and not args.force_result:
            result = json.loads(existing.read_text(encoding="utf-8"))
            if result.get("status") == "passed" and result.get("official_metric_accepted") is True:
                print(f"{model_id}: accepted result already exists; skipping", flush=True)
                continue
        command = [
            str(MODEL_SPECS[model_id]["python"]), str(Path(__file__).resolve()),
            "--worker-model-id", model_id,
            "--train-root", str(args.train_root),
            "--val-root", str(args.val_root),
            "--cache-root", str(args.cache_root),
            "--decode-workers", str(args.decode_workers),
            "--query-batch-size", str(args.query_batch_size),
        ]
        if args.batch_size:
            command.extend(["--batch-size", str(args.batch_size)])
        if args.force_features:
            command.append("--force-features")
        print(f"launching {model_id} with {MODEL_SPECS[model_id]['python']}", flush=True)
        completed = subprocess.run(command, cwd=ROOT)
        if completed.returncode != 0:
            failures.append({"model_id": model_id, "returncode": completed.returncode})
    if failures:
        print(json.dumps({"status": "failed", "failures": failures}, indent=2), flush=True)
        return 1
    print(json.dumps({"status": "complete", "models": requested}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
