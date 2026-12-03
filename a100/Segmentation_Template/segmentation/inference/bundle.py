"""将预测缓存及原始标注导出为 COCO 评测包，并校验产物完整性。"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import os
import platform
import sys
import tarfile
import time
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .coco_masks import decode_mask, encode_mask
from .config import add_model_arguments, project_path, resolve_run
from .dataset import (
    METRICS,
    Prediction,
    iter_records,
    load_dataset,
    read_cache,
    sha256,
    write_json,
)


def _write_encoded(path, data, digest):
    """写入已编码的图像字节，并返回摘要、文件大小和写入耗时。"""
    started = time.perf_counter()
    with path.open("wb") as stream:
        stream.write(data)
    return digest, len(data), time.perf_counter() - started


def _copy_original(source, destination, member_name=None):
    """逐块复制原文件或归档成员，在同一过程中计算摘要和文件大小。"""
    started = time.perf_counter()
    digest, count = hashlib.sha256(), 0

    def copy_stream(stream):
        """复制输入流到输出路径，并更新摘要与已写字节数。"""
        nonlocal count
        with destination.open("wb") as output:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
                output.write(block)
                count += len(block)

    if member_name and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as archive, archive.open(member_name) as stream:
            copy_stream(stream)
    elif member_name:
        with tarfile.open(source) as archive:
            member = archive.getmember(member_name)
            if not member.isfile():
                raise ValueError(
                    f"Original image archive member is not a regular file: {member_name}"
                )
            with archive.extractfile(member) as stream:
                copy_stream(stream)
    else:
        with source.open("rb") as stream:
            copy_stream(stream)
    return digest.hexdigest(), count, time.perf_counter() - started


class _ExportIO:
    """限量调度文件写入。

    工作线程写文件，调用线程统一维护文件摘要和导出统计。
    """

    def __init__(self, args):
        """读取线程数和队列容量，初始化等待队列与 I/O 计数。"""
        self.workers = args.io_workers
        self.byte_limit = args.queue_mib * 1024 * 1024
        self.file_limit = max(2, self.workers * 2)
        self.pending, self.pending_bytes = deque(), 0
        self.directories = set()
        self.executor = None
        self.stats = {
            "io_workers": self.workers,
            "pending_bytes_limit": self.byte_limit,
            "pending_files_limit": self.file_limit,
            "peak_pending_bytes": 0,
            "files_written": 0,
            "bytes_written": 0,
            "encoding_seconds": 0.0,
            "queue_wait_seconds": 0.0,
            "write_worker_seconds_sum": 0.0,
        }

    def _directory(self, path):
        """按需创建输出目录，并记住已创建的目录。"""
        if path not in self.directories:
            path.mkdir(parents=True, exist_ok=True)
            self.directories.add(path)

    def _record(self, result, hashes, relative):
        """接收一次写入的结果，登记摘要并更新 I/O 统计。"""
        digest, size, seconds = result
        hashes[relative] = digest
        self.stats["files_written"] += 1
        self.stats["bytes_written"] += size
        self.stats["write_worker_seconds_sum"] += seconds

    def _drain_one(self):
        """等待最早的写入完成，回收队列容量并记录等待时间。"""
        future, size, hashes, relative = self.pending.popleft()
        started = time.perf_counter()
        try:
            self._record(future.result(), hashes, relative)
        finally:
            self.pending_bytes -= size
            self.stats["queue_wait_seconds"] += time.perf_counter() - started

    def submit(self, function, arguments, hashes, relative, size=0):
        """在队列容量允许时提交写入任务，过大文件单独同步写入。"""
        while self.pending and self.pending[0][0].done():
            self._drain_one()
        if size > self.byte_limit:
            self.flush()
            self._record(function(*arguments), hashes, relative)
            return
        while self.pending and (
            len(self.pending) >= self.file_limit
            or self.pending_bytes + size > self.byte_limit
        ):
            self._drain_one()
        future = self.executor.submit(function, *arguments)
        self.pending.append((future, size, hashes, relative))
        self.pending_bytes += size
        self.stats["peak_pending_bytes"] = max(
            self.stats["peak_pending_bytes"], self.pending_bytes
        )

    def flush(self):
        """等待所有已提交的写入，并在回收队列后抛出首个异常。"""
        failure = None
        while self.pending:
            try:
                self._drain_one()
            except Exception as exc:
                if failure is None:
                    failure = exc
        if failure is not None:
            raise failure

    def __enter__(self):
        """启动文件写入线程池并返回调度器。"""
        self.executor = ThreadPoolExecutor(
            max_workers=self.workers, thread_name_prefix="export-write"
        )
        return self

    def __exit__(self, exception_type, exception, traceback):
        """在正常退出时完成剩余写入，并在结束前关闭线程池。"""
        try:
            if exception_type is None:
                self.flush()
        finally:
            self.executor.shutdown(wait=True, cancel_futures=True)


class _PredictionImages:
    """管理 JSON 导出模式下按需保存的预测掩码和预览。"""

    def __init__(self, writer, selection):
        """根据附件选择创建图像输出器，并在清单中登记附件索引。"""
        owner = self
        self.writer, self.selection = writer, selection
        self.has_binary_mask = False

        class SelectedMasks(ImageArtifacts):
            """只输出配置要求的标签图、预览图或两者。"""

            def _save(self, relative, image):
                """判断当前图像属于标签还是预览，按选择决定是否保存。"""
                parts = Path(relative).parts
                labels = (
                    "labels" in parts
                    or "instances" in parts
                    or (owner.has_binary_mask and "preview" not in parts)
                )
                if (
                    labels
                    and selection not in ("labels", "both")
                    or not labels
                    and selection not in ("preview", "both")
                ):
                    return None
                return super()._save(relative, image)

        manifest = writer.manifest
        self.artifacts = SelectedMasks(
            writer.output,
            manifest["categories"],
            manifest["task"],
            manifest["foreground_id"],
            writer.export_io,
        )
        self.index = {
            "version": 1,
            "selection": selection,
            "images": [],
            "sha256": self.artifacts.hashes,
            "category_colors": self.artifacts.description()["category_colors"],
            "valid_pixels": "Use each JSON image valid_mask RLE; previews mark ignored pixels magenta.",
        }
        manifest["prediction_images"] = self.index

    def add(self, unit):
        """为最新的评测单元生成预测图像，并记录对应样本及文件索引。"""
        import numpy as np

        image = self.writer.images[-1]
        valid = unit.get("valid_mask")
        if valid is None:
            valid = np.ones((image["height"], image["width"]), bool)
        else:
            valid = np.asarray(valid, bool)
        instances = unit.get("pred_instances") or []
        if self.writer.manifest["class_agnostic"]:
            category = self.writer.manifest["categories"][0]["id"]
            instances = [{**item, "category_id": category} for item in instances]
        self.has_binary_mask = (
            self.artifacts.task == "binary" and unit["prediction"] is not None
        )
        artifacts = self.artifacts._mask_images(
            "predictions", f"{image['id']:08d}", unit["prediction"], instances, valid
        )
        artifacts = {
            key: value for key, value in artifacts.items() if value is not None
        }
        if self.selection == "preview":
            for key in ("instances", "encoding", "instance_preview_note"):
                artifacts.pop(key, None)
        self.index["images"].append(
            {
                "image_id": image["id"],
                "sample_id": image["sample_id"],
                "width": image["width"],
                "height": image["height"],
                "artifacts": artifacts,
            }
        )


def _verify_artifact_files(path, hashes, workers, dimensions=None):
    """并行核对图像产物是否存在、摘要是否一致及尺寸是否符合清单。"""
    resolved_root = path.resolve()

    def check_image(name, expected):
        """验证单个图像文件的路径、SHA-256，并按需检查尺寸。"""
        if not isinstance(name, str) or not name or not isinstance(expected, str):
            raise ValueError("invalid image artifact hash entry")
        candidate = path / name
        if Path(name).is_absolute() or not candidate.resolve().is_relative_to(
            resolved_root
        ):
            raise ValueError(f"invalid image artifact path: {name}")
        if not candidate.is_file() or sha256(candidate) != expected:
            raise ValueError(f"image artifact missing or hash mismatch: {name}")
        if dimensions is not None:
            with Image.open(candidate) as image:
                if image.size != dimensions[name]:
                    raise ValueError(f"prediction image dimensions differ: {name}")
                image.verify()

    executor = ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="export-verify"
    )
    pending = deque()
    try:
        for name, expected in hashes.items():
            pending.append(executor.submit(check_image, name, expected))
            if len(pending) >= max(2, workers * 2):
                pending.popleft().result()
        while pending:
            pending.popleft().result()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def _validate_prediction_images(path, manifest, payload, workers):
    """校验可选预测附件的导出模式、样本覆盖、文件引用和摘要。"""
    metadata = manifest.get("metadata", {})
    mode, selection = (
        metadata.get("export_mode"),
        metadata.get("prediction_images", "none"),
    )
    index = manifest.get("prediction_images")
    if mode is not None and mode not in ("json", "full"):
        raise ValueError("invalid bundle export mode")
    if selection not in ("none", "labels", "preview", "both"):
        raise ValueError("invalid prediction image selection")
    if mode == "json" and "image_artifacts_sha256" in manifest:
        raise ValueError("JSON export must not contain full image artifacts")
    if mode == "full" and "image_artifacts_sha256" not in manifest:
        raise ValueError("Full export is missing full image artifact hashes")
    if selection == "none":
        if index is not None:
            raise ValueError("unexpected prediction image attachments")
        return
    if (
        mode != "json"
        or not isinstance(index, dict)
        or index.get("version") != 1
        or index.get("selection") != selection
    ):
        raise ValueError("prediction image index is missing or inconsistent")
    images = payload["ground_truth.json"]["images"]
    rows, hashes = index.get("images"), index.get("sha256")
    if (
        not isinstance(rows, list)
        or len(rows) != len(images)
        or not isinstance(hashes, dict)
    ):
        raise ValueError("prediction image coverage is incomplete")
    semantic_ids = {entry["image_id"] for entry in payload["semantic_predictions.json"]}
    instances = {}
    for entry in payload["predictions.json"]:
        instances.setdefault(entry["image_id"], []).append(entry)
    dimensions, resolved_paths = {}, set()
    for image, row in zip(images, rows):
        if not isinstance(row, dict) or any(
            row.get(key) != image[source]
            for key, source in [
                ("image_id", "id"),
                ("sample_id", "sample_id"),
                ("width", "width"),
                ("height", "height"),
            ]
        ):
            raise ValueError("prediction image identity or dimensions differ")
        artifacts = row.get("artifacts")
        native = instances.get(image["id"], [])
        has_labels = image["id"] in semantic_ids and manifest["task"] != "instance"
        available = has_labels or bool(native) or manifest["task"] == "instance"
        if (
            not isinstance(artifacts, dict)
            or artifacts.get("available") is not available
        ):
            raise ValueError("prediction mask availability differs from JSON")
        expected = set()
        if available and selection in ("preview", "both"):
            expected.add("preview")
        if selection in ("labels", "both"):
            if has_labels:
                expected.add("mask" if manifest["task"] == "binary" else "labels")
            if native or manifest["task"] == "instance":
                expected.add("instances")
        if (
            set(artifacts)
            & {"mask", "labels", "preview", "instances", "layout_preview"}
            != expected
        ):
            raise ValueError("prediction image selection coverage differs")
        references = [artifacts[key] for key in expected - {"instances"}]
        if "instances" in expected:
            masks = artifacts["instances"]
            if not isinstance(masks, list) or len(masks) != len(native):
                raise ValueError("prediction instance image coverage differs")
            for number, (mask, annotation) in enumerate(zip(masks, native), 1):
                if (
                    not isinstance(mask, dict)
                    or mask.get("instance_index") != number
                    or any(
                        mask.get(key) != annotation[key]
                        for key in ("category_id", "score")
                    )
                ):
                    raise ValueError("prediction instance image identity differs")
                references.append(mask.get("path"))
        for name in references:
            if (
                not isinstance(name, str)
                or not name.startswith("predictions/")
                or Path(name).as_posix() != name
                or ".." in Path(name).parts
                or (path / name).resolve() in resolved_paths
            ):
                raise ValueError("invalid or duplicate prediction image path")
            resolved_paths.add((path / name).resolve())
            dimensions[name] = (image["width"], image["height"])
    if set(hashes) != set(dimensions):
        raise ValueError("prediction image hashes do not match image references")
    _verify_artifact_files(path, hashes, workers, dimensions)


def _validate_bundle(path, manifest, workers):
    """核对最终评测包的文件摘要、类别、样本覆盖、掩码形状和图像附件。"""
    path = Path(path)
    if manifest.get("schema_version") != SCHEMA or manifest.get("complete") is not True:
        raise ValueError("unsupported or incomplete bundle manifest")
    required = {
        "ground_truth.json",
        "predictions.json",
        "semantic_ground_truth.json",
        "semantic_predictions.json",
    }
    if set(manifest.get("payload_sha256", {})) != required:
        raise ValueError("incomplete payload hash manifest")
    payload = {}
    for name, expected in manifest["payload_sha256"].items():
        data = (path / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"payload hash mismatch: {name}")
        text = data.decode("utf-8")
        del data
        payload[name] = json.loads(text)
        del text
    gt = payload["ground_truth.json"]
    if "image_artifacts_sha256" in manifest:
        hashes, references = manifest["image_artifacts_sha256"], set()
        for item in gt["images"]:
            artifacts = item.get("artifacts")
            if not artifacts or item["file_name"] != artifacts.get("image"):
                raise ValueError("image artifact coverage is incomplete")
            references.update([artifacts["image"], artifacts["valid_mask"]])
            references.update(x["path"] for x in artifacts["originals"])
            for role in ("ground_truth", "prediction"):
                masks = artifacts[role]
                references.update(
                    masks[key]
                    for key in ("mask", "labels", "preview", "layout_preview")
                    if key in masks
                )
                references.update(x["path"] for x in masks.get("instances", []))
        if set(hashes) != references:
            raise ValueError(
                "image artifact hash manifest does not match image references"
            )
        _verify_artifact_files(path, hashes, workers)
    if gt["categories"] != manifest["categories"]:
        raise ValueError("manifest and ground-truth categories differ")
    images = {im["id"]: im for im in gt["images"]}
    sample_ids = [x["sample_id"] for x in gt["images"]]
    if len(images) != len(gt["images"]) or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("duplicate images or samples")
    if (
        sample_ids != manifest["coverage_sample_ids"]
        or len(images) != manifest["expected_samples"]
        or len(images) != manifest["evaluated_samples"]
    ):
        raise ValueError("coverage mismatch in bundle")
    for im in images.values():
        if decode_mask(im["valid_mask"]).shape != (im["height"], im["width"]):
            raise ValueError("valid mask shape mismatch")
    for name in required:
        entries = (
            payload[name]["annotations"]
            if name == "ground_truth.json"
            else payload[name]
        )
        for entry in entries:
            if entry["image_id"] not in images:
                raise ValueError("annotation references an unknown image")
            im = images[entry["image_id"]]
            if decode_mask(entry["segmentation"]).shape != (
                im["height"],
                im["width"],
            ):
                raise ValueError("annotation mask shape mismatch")
            if name == "predictions.json" and not math.isfinite(entry["score"]):
                raise ValueError("nonfinite prediction score")
    _validate_prediction_images(path, manifest, payload, workers)
    return manifest, payload


def _load_verified_dataset(manifest, args):
    """重新加载源数据集，并核对其配置、划分和内容清单与推理缓存一致。"""
    request, expected = manifest["request"], manifest["dataset"]
    dataset_root = (
        Path(args.dataset_root or request["dataset_root"]).expanduser().resolve()
    )
    config = copy.deepcopy(manifest["config"])
    dataset = load_dataset(dataset_root, expected["name"], expected["splits"], config)
    checks = {
        "name": dataset.name,
        "splits": dataset.splits,
        "full_count": len(dataset),
        "categories": dataset.categories,
        "task": dataset.task,
        "ap_supported": dataset.ap_supported,
        "ap_reason": dataset.ap_reason,
        "manifest_status": dataset.manifest.get("status"),
    }
    for key, actual in checks.items():
        if expected.get(key) != actual:
            raise ValueError(f"Dataset differs from cached inference: {key}")
    count = expected.get("count")
    if type(count) is not int or count < 1 or count > len(dataset):
        raise ValueError("Prediction cache has an invalid selected sample count")
    if expected.get("scope") != ("subset" if count < len(dataset) else "full"):
        raise ValueError("Prediction cache scope does not match its sample count")
    if request.get("source_manifest_sha256") != sha256(
        dataset.manifest_root / "evaluation_samples.jsonl"
    ):
        raise ValueError("Dataset sample manifest changed since inference")
    dataset_manifest = dataset.manifest_root / "dataset_manifest.json"
    current_hash = sha256(dataset_manifest) if dataset_manifest.is_file() else None
    if request.get("dataset_manifest_sha256") != current_hash:
        raise ValueError("Dataset metadata manifest changed since inference")
    return dataset, config


def _export_environment(args):
    """记录 CPU 导出的运行环境、并发和队列参数。"""
    return {
        "actual_device": "cpu",
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "threads": args.threads,
        "io_workers": args.io_workers,
        "verify_workers": args.verify_workers,
        "queue_mib": args.queue_mib,
        "export_mode": args.export_mode,
        "prediction_images": args.prediction_images,
        "environment_overrides": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "")
        },
    }


def _write_export(model, cache, manifest, dataset, config, destination, args, started):
    """把预测与对应样本配对，生成评测单元、校验 COCO 产物并写出结果摘要。"""
    run_dir = destination.parent
    info, request = manifest["dataset"], manifest["request"]
    environment = copy.deepcopy(manifest["environment"])
    timing = copy.deepcopy(manifest["timing"])
    export_environment = _export_environment(args)
    mode, pictures = args.export_mode, args.prediction_images
    metadata = {
        "model_id": model.name,
        "dataset": info["name"],
        "splits": info["splits"],
        "scope": info["scope"],
        "selected_source_samples": info["count"],
        "full_source_samples": info["full_count"],
        "source_manifest_sha256": request["source_manifest_sha256"],
        "dataset_status": info["manifest_status"],
        "protocol": json_metadata(config),
        "seed": request["seed"],
        "run_id": manifest["run_id"],
        "environment": environment,
        "timing": timing,
        "export_environment": export_environment,
        "export_mode": mode,
        "prediction_images": pictures,
    }
    samples, units_count, writer, prediction_images = [], 0, None, None
    dataset_loading_seconds = 0.0
    native_outputs = run_dir / "native_outputs"
    print(
        f"[{model.name}] export mode={mode}, prediction_images={pictures}", flush=True
    )
    # 按缓存顺序回读标注，使用样本 ID 确认当前预测与真值一一对应。
    with _ExportIO(args) as export_io:
        for expected_index, record in enumerate(iter_records(cache, manifest)):
            load_started = time.perf_counter()
            sample = dataset.load(expected_index)
            dataset_loading_seconds += time.perf_counter() - load_started
            if record.get("sample_id") != sample.sample_id:
                raise ValueError(
                    f"Prediction cache sample ID differs at index {expected_index}"
                )
            prediction = Prediction(**record["prediction"])
            if writer is None:
                destination.mkdir(parents=True, exist_ok=False)
                ap_supported = dataset.ap_supported and prediction.metadata.get(
                    "ap_supported", config.get("ap_supported", True)
                )
                ap_reason = (
                    dataset.ap_reason
                    if not dataset.ap_supported
                    else prediction.metadata.get("ap_reason", config.get("ap_reason"))
                )
                task = dataset.task
                if prediction.metadata.get(
                    "native_task"
                ) == "bounding_box_detection" or (
                    sample.target is None
                    and task != "instance"
                    and prediction.semantic is None
                ):
                    task = "unsupported"
                metadata["iou_reason"] = prediction.metadata.get(
                    "iou_reason"
                ) or prediction.metadata.get("metrics_unavailable_reason")
                writer = BundleWriter(
                    destination,
                    categories=dataset.categories,
                    task=task,
                    expected_samples=info["count"],
                    ap_supported=ap_supported,
                    ap_reason=ap_reason,
                    class_agnostic=config.get("class_agnostic", False),
                    metadata=metadata,
                    export_io=export_io,
                )
                if mode == "json" and pictures != "none":
                    prediction_images = _PredictionImages(writer, pictures)
            probability = prediction.metadata.pop("native_probability", None)
            if mode == "full" and probability is not None:
                native_outputs.mkdir(parents=True, exist_ok=True)
                probability_path = (
                    native_outputs / f"{expected_index:06d}_probability.npz"
                )
                np.savez_compressed(probability_path, probability=probability)
                prediction.metadata["native_probability_path"] = os.path.relpath(
                    probability_path,
                    model,
                )
                prediction.metadata["native_probability_path_base"] = "model"
            del probability
            for unit in evaluation_units(sample, prediction):
                if mode == "json":
                    unit.pop("image", None)
                writer.add(**unit)
                if prediction_images is not None:
                    prediction_images.add(unit)
                units_count += 1
            samples.append(
                {
                    "sample_id": sample.sample_id,
                    "forward_seconds": prediction.forward_seconds,
                    "pipeline_seconds": record["pipeline_seconds"],
                    "metadata": json_metadata(prediction.metadata),
                }
            )
            if (
                expected_index == 0
                or (expected_index + 1) % 25 == 0
                or expected_index + 1 == info["count"]
            ):
                print(
                    f"[{model.name}] export {expected_index + 1}/{info['count']} {info['scope']}",
                    flush=True,
                )
        if writer is None or len(samples) != info["count"]:
            raise ValueError(
                "Prediction cache sample count differs from completed inference"
            )
        writer.manifest["expected_samples"] = units_count
        writer.manifest["metadata"]["evaluated_2d_units"] = units_count
        timing["evaluated_2d_units"] = units_count
        writer.manifest["metadata"]["export_seconds"] = time.perf_counter() - started
        print(
            f"[{model.name}] waiting for pending image writes before final validation",
            flush=True,
        )
        export_io.flush()
        writer.finalize()
        print(
            f"[{model.name}] validating complete bundle with {args.verify_workers} read workers",
            flush=True,
        )
        validation_started = time.perf_counter()
        _validate_bundle(destination, writer.manifest, args.verify_workers)
        writer.manifest["metadata"]["export_io"] = {
            **export_io.stats,
            "dataset_loading_seconds": dataset_loading_seconds,
            "validation_seconds": time.perf_counter() - validation_started,
            "verify_workers": args.verify_workers,
        }
        # 导出耗时包含图像与 JSON 写入，以及产物完整性校验。
        export_seconds = time.perf_counter() - started
        writer.manifest["metadata"]["export_seconds"] = export_seconds
    write_json(run_dir / "samples.json", samples)
    write_json(run_dir / "export_environment.json", export_environment)
    write_json(run_dir / "bundle.json", {"path": destination.name})
    write_json(
        run_dir / "results.json",
        {
            "status": "exported",
            "metrics": dict.fromkeys(METRICS),
            "bundle": str(destination),
            "metadata": writer.manifest["metadata"],
            "model_id": model.name,
            "run_id": manifest["run_id"],
            "environment": environment,
            "timing": timing,
            "export_environment": export_environment,
            "export_seconds": export_seconds,
            "request": request,
        },
    )
    # 允许从其他结果目录导入缓存，因此把原始推理环境和计时写到本次输出目录。
    write_json(run_dir / "environment.json", environment)
    write_json(run_dir / "timing.json", timing)
    write_json(destination / "manifest.json", writer.manifest)
    print(
        f"[{model.name}] exported {units_count} evaluation units to {destination}",
        flush=True,
    )


def image_for_unit(sample, prediction, index):
    """选择评测单元的输入图像或对应切片，并记录显示视图的来源。"""
    exact = prediction.metadata.get("evaluation_image")
    value = np.asarray(sample.image if exact is None else exact)
    display = {
        "source": "sample.image" if exact is None else "prediction.evaluation_image"
    }
    if exact is not None:
        display["transform"] = prediction.metadata.get(
            "evaluation_image_transform", "explicit evaluation image"
        )
    axis = sample.metadata.get("axis_order")
    if index:
        value = value[index]
        display.update(axis_order=axis, slice_index=list(index))
        if sample.metadata.get("original_indices"):
            display["original_frame_index"] = sample.metadata["original_indices"][
                index[0]
            ]
    elif axis == "cyx" and exact is None:
        bands = (
            [4, 3, 2]
            if sample.metadata.get("dataset_id") == "UKI-Flood"
            else list(range(min(3, value.shape[0])))
        )
        value = np.moveaxis(value[bands], 0, -1)
        display.update(
            axis_order=axis, band_indices=bands, purpose="multiband image preview"
        )
        if sample.metadata.get("dataset_id") == "UKI-Flood":
            display.update(band_names=["RED", "GREEN", "BLUE"], value_range=[0, 10000])
    return (value, display)


def _color(label):
    """将类别 ID 映射为固定的 RGB 预览颜色。"""
    value = int(label) + 1 if int(label) < 0 else int(label)
    color = [0, 0, 0]
    for shift in range(8):
        for channel in range(3):
            color[channel] |= (value >> channel & 1) << 7 - shift
        value >>= 3
    return color


def _display_image(value, display):
    """将二维或通道末尾的图像转换为 RGB 预览，并记录数值缩放信息。"""
    array = np.asarray(value)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim not in (2, 3) or (array.ndim == 3 and array.shape[-1] not in (3, 4)):
        raise ValueError(f"Image preview requires HW or HWC image: {array.shape}")
    details = dict(display or {})
    details.update(input_shape=list(array.shape), input_dtype=str(array.dtype))
    if array.dtype != np.uint8:
        finite = np.isfinite(array)
        finite_values = array[finite]
        if "value_range" in details:
            low, high = map(float, details["value_range"])
        elif (
            finite_values.size
            and finite_values.min() >= 0
            and (finite_values.max() <= 1)
        ):
            low, high = (0.0, 1.0)
        else:
            low = float(finite_values.min()) if finite_values.size else 0.0
            high = float(finite_values.max()) if finite_values.size else 0.0
        safe = np.where(finite, array, low).astype(np.float64)
        array = (
            np.rint(np.clip((safe - low) / (high - low), 0, 1) * 255).astype(np.uint8)
            if high > low
            else np.zeros(array.shape, np.uint8)
        )
        details.update(
            value_range=[low, high],
            conversion="linear display scaling to uint8; original data preserved separately",
            nonfinite_pixels=int((~finite).sum()),
        )
    return (Image.fromarray(array).convert("RGB"), details)


class ImageArtifacts:
    """保存输入视图、标注、预测和原始资源，并维护文件摘要索引。"""

    def __init__(self, output, categories, task, foreground_id, export_io):
        """初始化输出目录、类别、任务、写入调度器及原始文件索引。"""
        self.output = Path(output)
        self.categories = categories
        self.task = task
        self.foreground_id = foreground_id
        self.export_io = export_io
        self.hashes = {}
        self._originals_cache = {}

    def _save(self, relative, image):
        """编码 PIL 图像并计算摘要，再交给文件写入调度器。"""
        path = self.output / relative
        self.export_io._directory(path.parent)
        started = time.perf_counter()
        image_format = Image.registered_extensions()[path.suffix.lower()]
        with io.BytesIO() as buffer:
            image.save(buffer, format=image_format)
            data = buffer.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        self.export_io.stats["encoding_seconds"] += time.perf_counter() - started
        self.export_io.submit(
            _write_encoded,
            (path, data, digest),
            self.hashes,
            relative,
            len(data),
        )
        return relative

    def _originals(self, image_id, image, metadata):
        """复制并索引可获取的原始图像资源，复用已经导出的副本。"""
        assets = [
            a
            for a in metadata.get("source_assets", [])
            if a.get("role")
            in {
                "image",
                "image_sequence",
                "image_and_mask_float32",
                "ed_image",
                "es_image",
            }
        ]
        root = Path(metadata.get("dataset_root", "."))
        if not assets and metadata.get("image_path"):
            assets = [{"role": "image", "path": metadata["image_path"]}]
        key = (
            json.dumps([str(root), assets], sort_keys=True) if assets else str(image_id)
        )
        if key in self._originals_cache:
            return self._originals_cache[key]
        result = []
        source_key = hashlib.sha256(key.encode()).hexdigest()[:16]
        for index, asset in enumerate(assets):
            source = root / asset["path"]
            member_name = asset.get("archive_member")
            filename = Path(member_name or asset["path"]).name
            suffix = (
                ".nii.gz"
                if filename.lower().endswith(".nii.gz")
                else Path(filename).suffix
            )
            if len(suffix.encode()) > 16:
                suffix = ".bin"
            relative = f"images/original/{source_key}_{index}{suffix}"
            path = self.output / relative
            self.export_io._directory(path.parent)
            self.export_io.submit(
                _copy_original,
                (source, path, member_name),
                self.hashes,
                relative,
            )
            result.append(
                {
                    "path": relative,
                    "role": asset["role"],
                    "source_path": str(source),
                    "original_filename": filename,
                    "archive_member": member_name,
                    "copy": "original bytes",
                }
            )
        if not result:
            relative = self._save(f"images/original/{image_id:08d}.png", image)
            result.append(
                {
                    "path": relative,
                    "copy": "decoded input preview; source file was not provided",
                }
            )
        self._originals_cache[key] = result
        return result

    def _mask_images(self, role, stem, labels, instances, valid):
        """按任务导出二值掩码、类别标签或实例图，并生成预览。"""
        if self.task == "instance":
            labels = None
        available = labels is not None or self.task == "instance" or bool(instances)
        if not available:
            return {
                "available": False,
                "reason": "No native pixel mask is defined for this sample/task.",
            }
        result = {"available": True}
        preview = np.zeros((*valid.shape, 3), np.uint8)
        if labels is not None:
            labels = np.asarray(labels)
            if self.task == "binary":
                mask = (labels == self.foreground_id).astype(np.uint8) * 255
                result["mask"] = self._save(f"{role}/{stem}.png", Image.fromarray(mask))
                result["encoding"] = {
                    "background": 0,
                    "foreground": 255,
                    "foreground_category_id": self.foreground_id,
                }
                preview[:] = mask[..., None]
            else:
                for category in np.unique(labels):
                    preview[labels == category] = _color(category)
                if (
                    np.all(np.isfinite(labels))
                    and np.all(labels == labels.astype(np.int64))
                    and (labels.min() >= 0)
                    and (labels.max() <= 65535)
                ):
                    label_image = Image.fromarray(labels.astype(np.uint16))
                    name = f"{role}/labels/{stem}.png"
                elif labels.min() >= -2147483648 and labels.max() <= 2147483647:
                    label_image = Image.fromarray(labels.astype(np.int32))
                    name = f"{role}/labels/{stem}.tiff"
                else:
                    raise ValueError("Class labels must fit a lossless integer image")
                result["labels"] = self._save(name, label_image)
                result["encoding"] = (
                    "labels store original category IDs; preview uses the manifest palette"
                )
        instance_images = []
        for index, item in enumerate(instances, 1):
            mask = np.asarray(item["mask"], bool)
            record = {
                "path": self._save(
                    f"{role}/instances/{stem}_{index:04d}.png",
                    Image.fromarray(mask.astype(np.uint8) * 255),
                ),
                "instance_index": index,
                "category_id": int(item["category_id"]),
            }
            for key in ("score", "iscrowd"):
                if key in item:
                    record[key] = float(item[key]) if key == "score" else int(item[key])
            if "annotation_id" in item:
                record["source_annotation_id"] = int(item["annotation_id"])
            instance_images.append(record)
            if labels is None:
                preview[mask] = _color(index)
        if instances or self.task == "instance":
            result["instances"] = instance_images
            result["instance_preview_note"] = (
                "Later instances cover earlier ones in preview only; separate PNGs and COCO RLE retain overlaps."
            )
        preview[~valid] = [255, 0, 255]
        result["preview"] = self._save(
            f"{role}/preview/{stem}.png" if "mask" in result else f"{role}/{stem}.png",
            Image.fromarray(preview),
        )
        return result

    def _layout_preview(self, role, stem, original_view, output_size, metadata):
        """根据可识别的坐标系将框或多边形绘制为布局预览。"""
        dataset = metadata.get("dataset_id")
        if role == "prediction":
            records = metadata.get("raw_predictions")
            kind = "native_prediction"
        elif dataset == "DocLayNet":
            records = metadata.get("annotations")
            kind = "coco_xywh"
        else:
            document = metadata.get("document_annotation")
            if not isinstance(document, dict):
                return {
                    "layout_preview_reason": "No native layout annotations are available."
                }
            coordinate_size = metadata.get("annotation_coordinate_size")
            actual_size = [original_view.height, original_view.width]
            if coordinate_size != actual_size:
                return {
                    "layout_preview_reason": f"Annotation coordinate size {coordinate_size} differs from image {actual_size}; no verified alignment transform is available."
                }
            if dataset == "Real5-OmniDocBench":
                return {
                    "layout_preview_reason": "Real5 annotation coordinates refer to the original page; no verified deformation transform is available even when dimensions match."
                }
            if dataset != "OmniDocBench":
                return {
                    "layout_preview_reason": "Native annotation coordinate convention is not defined for this dataset."
                }
            records = document.get("layout_dets")
            kind = "omni_polygon"
        if not isinstance(records, list):
            return {
                "layout_preview_reason": "Native layout records are unavailable or have an unsupported format."
            }
        canvas = original_view.copy()
        draw = ImageDraw.Draw(canvas)
        drawn = skipped = ignored = 0
        for record in records:
            if not isinstance(record, dict):
                skipped += 1
                continue
            if kind == "coco_xywh":
                values = record.get("bbox")
                coordinate_kind = "xywh"
            elif kind == "omni_polygon":
                values = record.get("poly")
                coordinate_kind = "polygon"
            else:
                values = record.get("coordinate", record.get("poly"))
                coordinate_kind = (
                    "xyxy"
                    if "coordinate" in record
                    and isinstance(values, list)
                    and (len(values) == 4)
                    else "polygon"
                )
            if not isinstance(values, list) or any(
                (
                    not isinstance(x, (int, float, np.number))
                    or isinstance(x, (bool, np.bool_))
                    for x in values
                )
            ):
                skipped += 1
                continue
            values = np.asarray(values, dtype=np.float64)
            if values.ndim != 1 or not np.isfinite(values).all():
                skipped += 1
                continue
            if coordinate_kind in {"xywh", "xyxy"} and len(values) == 4:
                x1, y1, a, b = values
                x2, y2 = (x1 + a, y1 + b) if coordinate_kind == "xywh" else (a, b)
                if x2 <= x1 or y2 <= y1:
                    skipped += 1
                    continue
                points = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            elif (
                coordinate_kind == "polygon"
                and len(values) >= 6
                and (len(values) % 2 == 0)
            ):
                points = list(zip(values[::2], values[1::2]))
            else:
                skipped += 1
                continue
            is_ignored = bool(record.get("ignore", False))
            color = (
                (128, 128, 128)
                if is_ignored
                else (0, 160, 0)
                if role == "ground_truth"
                else (220, 0, 0)
            )
            draw.line(
                points + [points[0]], fill=color, width=max(1, min(canvas.size) // 300)
            )
            drawn += 1
            ignored += int(is_ignored)
        if records and (not drawn):
            return {
                "layout_preview_reason": f"All {len(records)} layout records have unsupported or invalid coordinates; no inferred boxes were drawn.",
                "layout_preview_annotations_skipped": skipped,
            }
        if canvas.size != output_size:
            canvas = canvas.resize(output_size, Image.Resampling.BILINEAR)
        directory = "ground_truth" if role == "ground_truth" else "predictions"
        return {
            "layout_preview": self._save(f"{directory}/layout/{stem}.png", canvas),
            "layout_preview_note": "Native layout outlines only, not segmentation masks. Drawn in original image coordinates, then resized only for display; ignored annotations are gray.",
            "layout_preview_annotations_drawn": drawn,
            "layout_preview_annotations_skipped": skipped,
            "layout_preview_ignored_annotations": ignored,
        }

    def export(
        self,
        image_id,
        image,
        target,
        prediction,
        valid,
        gt_instances,
        pred_instances,
        metadata,
    ):
        """为评测单元保存输入视图、有效像素、真值和预测，并返回文件索引。"""
        metadata = metadata or {}
        valid = np.asarray(valid, bool)
        preview, display = _display_image(image, metadata.get("image_display"))
        original_view = preview
        originals = self._originals(image_id, preview, metadata)
        height, width = valid.shape
        display["evaluation_shape"] = [height, width]
        if preview.size != (width, height):
            display["geometry"] = {
                "operation": "resize preview to evaluation grid",
                "interpolation": "bilinear",
                "from_size": list(preview.size),
                "to_size": [width, height],
            }
            preview = preview.resize((width, height), Image.Resampling.BILINEAR)
        else:
            display["geometry"] = {"operation": "unchanged"}
        stem = f"{image_id:08d}"
        result = {
            "image": self._save(f"images/{stem}.png", preview),
            "originals": originals,
            "image_display": display,
            "valid_mask": self._save(
                f"valid_masks/{stem}.png", Image.fromarray(valid.astype(np.uint8) * 255)
            ),
            "valid_encoding": "255=evaluated, 0=ignored; preview marks ignored pixels magenta",
            "ground_truth": self._mask_images(
                "ground_truth", stem, target, gt_instances, valid
            ),
            "prediction": self._mask_images(
                "predictions", stem, prediction, pred_instances, valid
            ),
        }
        if self.task == "unsupported":
            for role in ("ground_truth", "prediction"):
                if not result[role]["available"]:
                    result[role].update(
                        self._layout_preview(
                            role, stem, original_view, (width, height), metadata
                        )
                    )
        return result

    def description(self):
        """说明产物的类别颜色、尺寸、像素编码及生成规则。"""
        return {
            "version": 1,
            "authoritative_metrics": "JSON/RLE; pictures are exported from the same final masks",
            "category_colors": [
                {"id": c["id"], "name": c.get("name", ""), "rgb": _color(c["id"])}
                for c in self.categories
            ],
            "source_images": "images/original contains byte copies when source assets are provided",
            "evaluation_images": "images/*.png matches COCO image width/height; conversions recorded per image",
            "mask_images": "binary 0/255; semantic labels preserve IDs; each instance has its own 0/255 PNG",
            "layout_previews": "Native bbox/polygon outlines where the coordinate frame is known; mask availability and segmentation metrics remain unchanged.",
        }


METRIC_KEYS = ("mIoU", "IoU", "Mask AP@[.50:.95]", "AP50", "AP75")

REGION_AP_DEFINITION = "class_region_ap_v1"

SCHEMA = "segmentation-coco-bundle/v1"


encode_rle = encode_mask
decode_rle = decode_mask


def _annotation(mask, image_id, category_id, annotation_id=None, score=None, iscrowd=0):
    """将掩码转换为 COCO 标注，按需附加边界框、面积和预测置信度。"""
    rle = encode_mask(mask)
    result = {
        "image_id": image_id,
        "category_id": int(category_id),
        "segmentation": rle,
    }
    if annotation_id is not None:
        ys, xs = np.nonzero(np.asarray(mask, bool))
        bbox = (
            [
                int(xs.min()),
                int(ys.min()),
                int(xs.max() - xs.min() + 1),
                int(ys.max() - ys.min() + 1),
            ]
            if len(xs)
            else [0, 0, 0, 0]
        )
        result.update(
            id=annotation_id, area=int(len(xs)), bbox=bbox, iscrowd=int(iscrowd)
        )
    if score is not None:
        if not math.isfinite(float(score)):
            raise ValueError("instance score must be finite")
        result["score"] = float(score)
    return result


class BundleWriter:
    """汇集评测单元的预测、标注和产物，生成 COCO 数据及完整性清单。"""

    def __init__(
        self,
        output,
        *,
        categories,
        task,
        expected_samples,
        ap_supported=False,
        ap_reason=None,
        metadata=None,
        class_agnostic=False,
        foreground_id=1,
        export_io,
    ):
        """设置导出任务、类别和前景 ID，并初始化清单及累计缓冲区。"""
        self.output = Path(output)
        self.export_io = export_io
        ids = [int(c["id"]) for c in categories]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate category IDs")
        if class_agnostic and len(ids) != 1:
            raise ValueError("class-agnostic bundles require one foreground category")
        if task not in {"binary", "semantic", "instance", "panoptic", "unsupported"}:
            raise ValueError(f"Unknown task: {task}")
        self.manifest = {
            "schema_version": SCHEMA,
            "task": task,
            "categories": categories,
            "expected_samples": int(expected_samples),
            "ap_supported": bool(ap_supported),
            "ap_reason": ap_reason,
            "class_agnostic": bool(class_agnostic),
            "foreground_id": ids[0] if len(ids) == 1 else int(foreground_id),
            "metadata": metadata or {},
        }
        self.manifest["evaluation_protocols"] = {
            "primary_ap": REGION_AP_DEFINITION
            if task != "unsupported"
            else "native_bbox_v1",
            "ap_supported_field_means": "native_instance_ap_supported",
            "native_instance_ap_supported": bool(ap_supported),
        }
        self.images, self.gt, self.pred, self.semantic_gt, self.semantic_pred = (
            [],
            [],
            [],
            [],
            [],
        )
        self.sample_ids = set()
        self.image_artifacts = None

    def add(
        self,
        sample_id,
        target,
        prediction,
        *,
        gt_instances=None,
        pred_instances=None,
        valid_mask=None,
        shape=None,
        metadata=None,
        image=None,
    ):
        """添加一个评测单元的图像记录、有效像素和语义或实例标注。"""
        input_image = image
        if str(sample_id) in self.sample_ids:
            raise ValueError(f"duplicate sample ID: {sample_id}")
        gt_instances, pred_instances = (gt_instances or [], pred_instances or [])
        if self.manifest["class_agnostic"]:
            cid = self.manifest["categories"][0]["id"]
            gt_instances = [{**x, "category_id": cid} for x in gt_instances]
            pred_instances = [{**x, "category_id": cid} for x in pred_instances]
        arrays = [
            np.asarray(x) for x in (target, prediction, valid_mask) if x is not None
        ]
        arrays += [np.asarray(x["mask"]) for x in gt_instances + pred_instances]
        if shape is None:
            if not arrays:
                raise ValueError("shape is required for a sample without masks")
            shape = arrays[0].shape
        shape = tuple(shape)
        if len(shape) != 2 or any((a.shape != shape for a in arrays)):
            raise ValueError(
                f"inconsistent mask shape, expected {shape}: {[a.shape for a in arrays]}"
            )
        height, width = shape
        valid = (
            np.ones(shape, bool) if valid_mask is None else np.asarray(valid_mask, bool)
        )
        if target is not None and prediction is None:
            raise ValueError("semantic prediction missing for a ground truth sample")
        category_ids = {int(c["id"]) for c in self.manifest["categories"]}
        if target is not None:
            unexpected = (
                set(np.unique(np.asarray(target)[valid]).tolist()) - category_ids
            )
            if unexpected:
                raise ValueError(
                    f"ground truth contains unknown valid categories: {unexpected}"
                )
        for instance in gt_instances + pred_instances:
            if int(instance["category_id"]) not in category_ids and (
                not self.manifest["class_agnostic"]
            ):
                raise ValueError(
                    f"unknown instance category: {instance['category_id']}"
                )
        for instance in pred_instances:
            if "score" not in instance or not math.isfinite(float(instance["score"])):
                raise ValueError("instance score must be finite")
        image_id = len(self.images) + 1
        image = {
            "id": image_id,
            "file_name": str(sample_id),
            "width": width,
            "height": height,
            "sample_id": str(sample_id),
            "valid_mask": encode_mask(valid),
            "metadata": metadata or {},
        }
        new_gt = [
            _annotation(
                x["mask"],
                image_id,
                x["category_id"],
                len(self.gt) + i + 1,
                iscrowd=x.get("iscrowd", 0),
            )
            for i, x in enumerate(gt_instances)
        ]
        new_pred = [
            _annotation(x["mask"], image_id, x["category_id"], score=x["score"])
            for x in pred_instances
        ]
        sg, sp = ([], [])
        if self.manifest["task"] == "instance":
            for entries, destination in [(gt_instances, sg), (pred_instances, sp)]:
                for cid in sorted({int(x["category_id"]) for x in entries}):
                    union = np.zeros(shape, bool)
                    for item in entries:
                        if int(item["category_id"]) == cid:
                            union |= np.asarray(item["mask"], bool)
                    destination.append(_annotation(union, image_id, cid))
        else:
            for array, destination in [(target, sg), (prediction, sp)]:
                if array is not None:
                    array = np.asarray(array)
                    for cid in np.unique(array):
                        destination.append(
                            _annotation(array == cid, image_id, int(cid))
                        )
        image["semantic_available"] = self.manifest["task"] == "instance" or (
            target is not None and prediction is not None
        )
        if input_image is not None:
            if self.image_artifacts is None:
                self.image_artifacts = ImageArtifacts(
                    self.output,
                    self.manifest["categories"],
                    self.manifest["task"],
                    self.manifest["foreground_id"],
                    self.export_io,
                )
            artifacts = self.image_artifacts.export(
                image_id,
                input_image,
                target,
                prediction,
                valid,
                gt_instances,
                pred_instances,
                metadata,
            )
            image.update(file_name=artifacts["image"], artifacts=artifacts)
        self.images.append(image)
        self.gt.extend(new_gt)
        self.pred.extend(new_pred)
        self.semantic_gt.extend(sg)
        self.semantic_pred.extend(sp)
        self.sample_ids.add(str(sample_id))

    def finalize(self):
        """检查样本覆盖，写出四份 COCO JSON 并将摘要收录到清单。"""
        if len(self.images) != self.manifest["expected_samples"] or not self.images:
            raise ValueError(
                f"coverage mismatch: {len(self.images)} / {self.manifest['expected_samples']}"
            )
        self.output.mkdir(parents=True, exist_ok=True)
        payloads = {
            "ground_truth.json": {
                "info": {"description": "Native instance ground truth"},
                "images": self.images,
                "annotations": self.gt,
                "categories": self.manifest["categories"],
            },
            "predictions.json": self.pred,
            "semantic_ground_truth.json": self.semantic_gt,
            "semantic_predictions.json": self.semantic_pred,
        }
        hashes = {}
        for name, payload in payloads.items():
            write_json(self.output / name, payload)
            hashes[name] = sha256(self.output / name)
        self.manifest.update(
            evaluated_samples=len(self.images),
            payload_sha256=hashes,
            coverage_sample_ids=[x["sample_id"] for x in self.images],
            complete=True,
        )
        if self.image_artifacts is not None:
            if any(("artifacts" not in item for item in self.images)):
                raise ValueError("image artifacts must cover every evaluation unit")
            self.manifest.update(
                image_artifacts_sha256=self.image_artifacts.hashes,
                image_artifacts=self.image_artifacts.description(),
            )


def json_metadata(value):
    """将路径、标量和容器转换为可写入 JSON 的形式，以形状和类型描述数组。"""
    if isinstance(value, np.ndarray):
        return {"array_shape": list(value.shape), "array_dtype": str(value.dtype)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): json_metadata(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_metadata(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return str(value)


def evaluation_units(sample, prediction):
    """校验预测和真值的几何尺寸，将样本转换为一个或多个二维评测单元。"""
    target = prediction.metadata.get("evaluation_target", sample.target)
    valid = prediction.metadata.get("evaluation_valid_mask", sample.valid_mask)
    semantic = prediction.semantic
    metadata = json_metadata({**sample.metadata, **prediction.metadata})
    if target is not None:
        target = np.asarray(target)
        shape = target.shape
    elif semantic is not None:
        shape = np.asarray(semantic).shape
    elif sample.instances:
        shape = np.asarray(sample.instances[0]["mask"]).shape
    elif prediction.instances:
        shape = np.asarray(prediction.instances[0]["mask"]).shape
    elif hasattr(sample.image, "size") and isinstance(sample.image.size, tuple):
        shape = (sample.image.height, sample.image.width)
    else:
        shape = np.asarray(sample.image).shape[:2]
    if len(shape) < 2:
        raise ValueError(f"Cannot determine evaluation image shape: {shape}")
    if any((dimension <= 0 for dimension in shape)):
        raise ValueError(f"All evaluation dimensions must be positive: {shape}")
    if semantic is not None and np.asarray(semantic).shape != shape:
        raise ValueError(
            f"prediction/GT shape mismatch: {np.asarray(semantic).shape} vs {shape}"
        )
    if valid is not None and np.asarray(valid).shape != shape:
        raise ValueError("valid-mask / evaluation geometry mismatch")
    if len(shape) > 2 and (sample.instances or prediction.instances):
        raise ValueError("3D instance AP is not defined by the 2D COCO protocol")
    for index in np.ndindex(shape[:-2]):
        suffix = "/slice_" + "_".join(map(str, index)) if index else ""
        image, display = image_for_unit(sample, prediction, index)
        unit = dict(
            sample_id=sample.sample_id + suffix,
            target=None if target is None else np.asarray(target)[index],
            prediction=None if semantic is None else np.asarray(semantic)[index],
            valid_mask=None if valid is None else np.asarray(valid)[index],
            gt_instances=sample.instances,
            pred_instances=prediction.instances,
            shape=shape[-2:],
            image=image,
            metadata={
                **metadata,
                "source_sample_id": sample.sample_id,
                "slice_index": list(index),
                "image_display": display,
            },
        )
        yield unit


def main(argv=None):
    """解析导出参数，读取并核对推理缓存，再生成对应模型的 COCO 评测包。"""
    parser = argparse.ArgumentParser(
        description="Export a COCO bundle from saved predictions."
    )
    add_model_arguments(parser)
    parser.add_argument(
        "--cache", type=Path, help="Defaults to prediction_cache under --result-dir"
    )
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--export-mode", choices=("json", "full"), default="json")
    parser.add_argument(
        "--prediction-images",
        choices=("none", "labels", "preview", "both"),
        default="none",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--io-workers", type=int, default=2)
    parser.add_argument("--verify-workers", type=int, default=2)
    parser.add_argument("--queue-mib", type=int, default=64)
    args = parser.parse_args(argv)
    if min(args.threads, args.io_workers, args.verify_workers, args.queue_mib) < 1:
        parser.error("Thread, worker and queue limits must be positive")
    if args.export_mode == "full" and args.prediction_images != "none":
        parser.error("--export-mode full already includes prediction images")
    try:
        _, _, model, result = resolve_run(args)
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    destination = result / "coco_bundle"
    native_outputs = result / "native_outputs"
    if args.export_mode == "full" and (
        native_outputs.exists() or native_outputs.is_symlink()
    ):
        parser.error(
            f"{native_outputs} already exists. Move it or choose a new --result-dir."
        )
    if destination.exists() or destination.is_symlink():
        parser.error(
            f"{destination} already exists. Move it or choose a new --result-dir."
        )
    cache = project_path(args.cache) if args.cache else result / "prediction_cache"
    if args.dataset_root is not None:
        args.dataset_root = project_path(args.dataset_root)
    manifest = read_cache(cache)
    if manifest["model_id"] != model.name:
        parser.error(f"{cache} contains predictions for a different model")
    started = time.perf_counter()
    dataset, config = _load_verified_dataset(manifest, args)
    _write_export(
        model,
        cache,
        manifest,
        dataset,
        config,
        destination,
        args,
        started,
    )


if __name__ == "__main__":
    main()
