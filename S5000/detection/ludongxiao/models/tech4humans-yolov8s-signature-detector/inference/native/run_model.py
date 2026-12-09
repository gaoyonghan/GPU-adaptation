#!/usr/bin/env python3
"""Run the official signature checkpoint on Ascend and export COCO inputs."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable

from PIL import Image

MODEL = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name("models.json")
Image.MAX_IMAGE_PIXELS = None


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


@dataclass
class PreparedDataset:
    annotation: dict[str, Any]
    read_image: Callable[[dict[str, Any]], Image.Image]
    close: Callable[[], None]
    extras: dict[int, dict[str, Any]] | None = None


def ensure_coco_fields(annotation: dict[str, Any]) -> dict[str, Any]:
    annotation.setdefault("info", {})
    annotation.setdefault("licenses", [])
    annotation.setdefault("annotations", [])
    return annotation


def prepare_parquet_detection(dataset: dict[str, Any], root: Path) -> PreparedDataset:
    import pyarrow.parquet as parquet

    rows: list[dict[str, Any]] = []
    for relative in dataset["paths"]:
        rows.extend(parquet.read_table(root / relative).to_pylist())
    names = dataset["class_names"]
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    image_bytes: dict[int, bytes] = {}
    annotation_id = 1
    seen_ids: set[int] = set()
    for row_number, row in enumerate(rows, 1):
        image_id = int(row.get("image_id", row_number))
        while image_id in seen_ids:
            image_id += 10_000_000
        seen_ids.add(image_id)
        payload = row["image"]
        data = payload["bytes"] if isinstance(payload, dict) else payload
        if not data:
            raise RuntimeError(f"Parquet 第 {row_number} 行没有内嵌图像")
        image_bytes[image_id] = data
        with Image.open(io.BytesIO(data)) as opened:
            width, height = opened.size
        images.append({"id": image_id, "file_name": (payload.get("path") if isinstance(payload, dict) else None) or f"{image_id}.jpg", "width": width, "height": height})
        objects = row.get("objects") or {}
        boxes = objects.get("bbox") or []
        categories = objects.get("category") or []
        areas = objects.get("area") or []
        for offset, (box, category) in enumerate(zip(boxes, categories)):
            values = [float(value) for value in box]
            if dataset["bbox_format"] == "xyxy":
                x1, y1, x2, y2 = values
                coco_box = [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]
            elif dataset["bbox_format"] == "xywh":
                coco_box = values
            else:
                raise RuntimeError(f"未知 Parquet bbox 格式: {dataset['bbox_format']}")
            area = float(areas[offset]) if offset < len(areas) else coco_box[2] * coco_box[3]
            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": int(category) - int(dataset.get("category_index_base", 0)) + 1,
                "bbox": coco_box,
                "area": area,
                "iscrowd": 0,
            })
            annotation_id += 1
    annotation = ensure_coco_fields({
        "images": images,
        "annotations": annotations,
        "categories": [{"id": index + 1, "name": name} for index, name in enumerate(names)],
    })

    def read_image(info: dict[str, Any]) -> Image.Image:
        with Image.open(io.BytesIO(image_bytes[int(info["id"])])) as opened:
            return opened.convert("RGB")

    return PreparedDataset(annotation, read_image, lambda: None)


def label_mapping(model_names: dict[int, str], categories: list[dict[str, Any]]) -> dict[int, int]:
    categories_by_name = {normalize_label(str(item["name"])): int(item["id"]) for item in categories}
    mapping = {int(index): categories_by_name[normalize_label(name)] for index, name in model_names.items() if normalize_label(name) in categories_by_name}
    if len(model_names) == 1 and len(categories) == 1:
        mapping[next(iter(model_names))] = int(categories[0]["id"])
    if not mapping:
        raise RuntimeError(f"模型标签与数据集类别没有交集: model={model_names}, dataset={categories}")
    return mapping


def normalize_label(value: str) -> str:
    aliases = {
        "aeroplane": "airplane", "motorbike": "motorcycle", "sofa": "couch",
        "tvmonitor": "tv", "diningtable": "dining table", "pottedplant": "potted plant",
        "licenseplate": "license plate", "licence plate": "license plate", "number plate": "license plate",
        "down": "down", "up": "up",
    }
    normalized = " ".join(value.lower().replace("_", " ").replace("-", " ").split())
    compact = normalized.replace(" ", "")
    return aliases.get(normalized, aliases.get(compact, normalized))


def run(args, spec, dataset):
    from npu_predictor import create_predictor

    prepared = prepare_parquet_detection(dataset, args.dataset_root)
    try:
        annotation = prepared.annotation
        images = annotation["images"]
        if len(images) != dataset["expected_images"]:
            raise ValueError(f"Expected {dataset['expected_images']} test images, got {len(images)}.")
        selected = images[:args.max_images] if args.max_images else images
        ids = [row["id"] for row in selected]
        selected_set = set(ids)
        weight = MODEL / "weights" / spec["model_id"] / spec["model"]["weight_file"]
        with weight.open("rb") as stream:
            weight_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if weight_hash != spec["model"]["weight_sha256"]:
            raise ValueError(f"Checkpoint SHA-256 differs from the recorded release: {weight}")
        names, predict, timings = create_predictor(weight, spec["protocol"])
        mapping = label_mapping(names, annotation["categories"])
        for info in selected:
            detections = []
            for box, score, label in predict(prepared.read_image(info)):
                if label not in mapping:
                    continue
                x1, y1, x2, y2 = box
                detections.append({
                    "image_id": info["id"], "category_id": mapping[label],
                    "bbox": [x1, y1, max(0., x2 - x1), max(0., y2 - y1)], "score": score,
                })
            append_jsonl(args.output_root / "predictions.jsonl", {
                "image_id": info["id"], "detections": detections,
            })
        if len(timings) != len(selected):
            raise RuntimeError("The forward timing count differs from the selected image count.")
        atomic_json(args.output_root / "annotations.coco.json", dict(
            annotation, images=selected,
            annotations=[row for row in annotation["annotations"] if row["image_id"] in selected_set],
        ))
        return {
            "state": "partial_complete" if args.max_images else "complete",
            "completed_images": len(selected), "total_images": len(images), "image_ids": ids,
            "class_mapping": mapping,
            "dataset_snapshot": {
                "images": len(images), "annotations": len(annotation["annotations"]),
                "annotation_sha256": hashlib.sha256(json.dumps(
                    annotation, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                ).encode()).hexdigest(),
            },
            "forward_seconds_per_image": timings,
        }
    finally:
        prepared.close()


def main():
    manifest = json.loads(MANIFEST.read_text())
    spec, = manifest["models"]
    dataset = manifest["datasets"][spec["dataset"]["id"]]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=MODEL / "../../../../dataset")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", choices=("musa:0",), default="musa:0")
    parser.add_argument("--max-images", type=int, required=True)
    args = parser.parse_args()
    if not 0 <= args.max_images < dataset["expected_images"]:
        parser.error("Use 0 for full inference or a positive limit smaller than the test split.")
    args.output_root.mkdir(parents=True, exist_ok=False)
    status = {
        "state": "running", "sequence": spec["sequence"], "model_id": spec["model_id"],
        "manifest_snapshot": spec, "device": args.device, "dtype": "float32", "batch_size": 1,
        "max_images": args.max_images, "runtime_versions": {
            name: version(name) for name in ("torch", "torch-musa", "torchvision", "ultralytics", "pyarrow", "Pillow")
        },
    }
    status_path = args.output_root / "status.json"
    atomic_json(status_path, status)
    started = time.perf_counter()
    try:
        status.update(run(args, spec, dataset))
    except BaseException as exc:
        status.update(state="failed", error=repr(exc))
        raise
    finally:
        status["elapsed_seconds"] = time.perf_counter() - started
        atomic_json(status_path, status)


if __name__ == "__main__":
    main()
