#!/usr/bin/env python3
"""读取已导出的 COCO 评测包，并计算像素 IoU、类别区域 Mask AP 和原生实例 AP。"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path

from inference.coco_masks import decode_mask, encode_mask
from inference.config import add_model_arguments, project_path, resolve_run

encode_rle = encode_mask
decode_rle = decode_mask

SCHEMA = "segmentation-coco-bundle/v1"
RESULT_SCHEMA = "segmentation-evaluation/v2"
REGION_AP_DEFINITION = "class_region_ap_v1"
AP_KEYS = ("Mask AP@[.50:.95]", "AP50", "AP75")
METRIC_KEYS = ("mIoU", "IoU", *AP_KEYS)
PAYLOADS = (
    "ground_truth.json",
    "predictions.json",
    "semantic_ground_truth.json",
    "semantic_predictions.json",
)


def write_json(path, value):
    """创建输出目录，并将评测结果写为JSON。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def read_object(path):
    """读取 JSON 文件并校验顶层内容为对象。"""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected object: " + str(path))
    return value


def _annotation(mask, image_id, category_id, annotation_id=None, score=None, iscrowd=0):
    """构造 COCO 掩码标注，并为真值附加面积和边界框、为预测附加分数。"""
    import numpy as np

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


def read_manifest(bundle):
    """读取已导出的清单，并计算用于标识这次评测输入的摘要。"""
    raw = (bundle / "manifest.json").read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def read_payload(bundle):
    """读取评分所用的标注和预测 JSON。"""
    return {name: json.loads((bundle / name).read_bytes()) for name in PAYLOADS}


def _class_regions(annotations):
    """按图像 ID 和类别 ID 对标注的游程编码分组。"""
    groups = {}
    for ann in annotations:
        groups.setdefault(ann["image_id"], {}).setdefault(
            int(ann["category_id"]), []
        ).append(ann["segmentation"])
    return groups


def _union(rles, shape):
    """将同一图像同一类别的多个掩码合并为一个布尔掩码。"""
    import numpy as np

    result = np.zeros(shape, bool)
    for rle in rles:
        result |= decode_mask(rle)
    return result


def _coco_mask_ap(ground_truth, predictions, *, use_categories=True):
    """调用 pycocotools 计算 Mask AP、AP50 和 AP75，并保留评测日志。"""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()) as log:
        coco_gt = COCO()
        coco_gt.dataset = ground_truth
        coco_gt.createIndex()
        if predictions:
            coco_dt = coco_gt.loadRes(
                [{k: v for k, v in p.items() if k != "bbox"} for p in predictions]
            )
        else:
            coco_dt = COCO()
            coco_dt.dataset = {
                "images": ground_truth["images"],
                "categories": ground_truth["categories"],
                "annotations": [],
            }
            coco_dt.createIndex()
        evaluator = COCOeval(coco_gt, coco_dt, "segm")
        evaluator.params.imgIds = [im["id"] for im in ground_truth["images"]]
        evaluator.params.useCats = int(use_categories)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return (
        {
            key: float(value) if value >= 0 else None
            for key, value in zip(AP_KEYS, evaluator.stats[:3])
        },
        log.getvalue(),
    )


def _region_ap(manifest, payload):
    """对每张图的类别并集掩码计算 COCO Mask AP。

    预测统一使用 1.0 分，样本 ID 的排序固定了同分掩码的匹配顺序。
    """
    categories = manifest["categories"]
    if manifest["task"] == "binary" or len(categories) == 1:
        categories = [
            c for c in categories if int(c["id"]) == manifest["foreground_id"]
        ]
    categories = sorted(categories, key=lambda c: int(c["id"]))
    category_ids = {int(c["id"]) for c in categories}
    gt_regions = _class_regions(payload["semantic_ground_truth.json"])
    pred_regions = _class_regions(payload["semantic_predictions.json"])
    images, actual, predicted = ([], [], [])
    ignored = 0
    for im in sorted(
        payload["ground_truth.json"]["images"], key=lambda x: str(x["sample_id"])
    ):
        valid = decode_mask(im["valid_mask"])
        if not valid.any():
            ignored += 1
            continue
        image_id = len(images) + 1
        images.append(
            {
                "id": image_id,
                "width": im["width"],
                "height": im["height"],
                "sample_id": im["sample_id"],
            }
        )
        shape = (im["height"], im["width"])
        present = set(gt_regions.get(im["id"], {})) | set(
            pred_regions.get(im["id"], {})
        )
        for cid in sorted(present & category_ids):
            for regions, destination, is_gt in (
                (gt_regions, actual, True),
                (pred_regions, predicted, False),
            ):
                mask = _union(regions.get(im["id"], {}).get(cid, []), shape) & valid
                if mask.any():
                    destination.append(
                        _annotation(
                            mask,
                            image_id,
                            cid,
                            annotation_id=len(destination) + 1 if is_gt else None,
                            score=None if is_gt else 1.0,
                        )
                    )
    protocol = {
        "definition": REGION_AP_DEFINITION,
        "metric_kind": "derived_class_region_mask_ap",
        "region_definition": "one union mask per image and category, intersected with valid pixels",
        "score_policy": "constant 1.0 for every model; does not evaluate confidence ranking",
        "tie_order": "lexicographic sample_id, canonical image IDs, then category ID",
        "tie_limitation": "Equal-score COCO AP depends on this fixed sample order.",
        "category_policy": "foreground only for binary; all declared categories for multiclass",
        "crowd_policy": "class unions include all valid labelled pixels; native_instance_metrics separately retains native crowd-ignore rules",
        "category_ids": [int(c["id"]) for c in categories],
        "iou_type": "segm",
        "iou_thresholds": [round(0.5 + 0.05 * i, 2) for i in range(10)],
        "max_dets": [1, 10, 100],
        "use_categories": True,
        "evaluated_image_count": len(images),
        "ignored_image_count": ignored,
        "ground_truth_region_count": len(actual),
        "prediction_region_count": len(predicted),
    }
    if not actual:
        return (
            dict.fromkeys(AP_KEYS),
            {
                key: "No eligible class-region ground truth on valid pixels; region AP is undefined."
                for key in AP_KEYS
            },
            protocol,
        )
    dataset = {
        "info": {"description": REGION_AP_DEFINITION},
        "images": images,
        "categories": categories,
        "annotations": actual,
    }
    metrics, log = _coco_mask_ap(dataset, predicted)
    protocol["coco_summary"] = log
    reasons = {
        key: "No eligible class-region ground truth."
        for key, value in metrics.items()
        if value is None
    }
    return (metrics, reasons, protocol)


def _apply_forward_timing_override(result, path, output=None):
    """核对补充计时与当前模型、推理批次和评测包是否匹配，再合并前向耗时。"""
    metadata = result["metadata"]
    model_id = metadata.get("model_id")
    if (
        not isinstance(model_id, str)
        or not model_id
        or model_id in (".", "..")
        or "/" in model_id
        or "\\" in model_id
    ):
        return result
    bundle_path = Path(path).resolve()
    run_directory = bundle_path.parent
    result_directory = next(
        (
            parent
            for parent in bundle_path.parents
            if parent.name == "result"
            and parent.parent.name == model_id
            and parent.parent.parent.name in {"Model", "models"}
        ),
        None,
    )
    candidates = []
    if result_directory is not None:
        candidates = [
            run_directory / "forward_timing.json",
            result_directory / "forward_timing.json",
        ]
        if output is not None:
            destination = Path(output).resolve().parent
            if destination.is_relative_to(result_directory):
                candidates.insert(0, destination / "forward_timing.json")
    candidates = dict.fromkeys(candidates)
    for candidate in candidates:
        if any(item.is_symlink() for item in (candidate, *list(candidate.parents)[:3])):
            raise ValueError(
                f"Forward timing override must not use symlinks: {candidate}"
            )
        if not candidate.is_file():
            continue
        override = json.loads(candidate.read_text(encoding="utf-8"))
        if not isinstance(override, dict):
            raise ValueError(f"Forward timing override must be an object: {candidate}")
        identity = {
            "model_id": model_id,
            "original_run_id": metadata.get("run_id"),
            "bundle_manifest_sha256": result["bundle_manifest_sha256"],
            "source_manifest_sha256": metadata.get("source_manifest_sha256"),
        }
        # 跳过身份字段与本次推理不匹配的补充前向计时。
        if any(
            key in override and override[key] != value
            for key, value in identity.items()
        ):
            continue
        if override.get(
            "schema_version"
        ) != "segmentation-forward-timing-override/v1" or any(
            not isinstance(value, str) or not value or override.get(key) != value
            for key, value in identity.items()
        ):
            raise ValueError(
                f"Invalid forward timing override identity or schema: {candidate}"
            )
        fields = override.get("forward_fields")
        required = {
            "total_forward_seconds",
            "mean_forward_ms",
            "forward_timed_sample_count",
            "forward_time_reason",
        }
        if not isinstance(fields, dict) or set(fields) != required:
            raise ValueError(f"Invalid forward timing override fields: {candidate}")
        benchmark = override.get("benchmark_timing")
        provenance = override.get("provenance")
        if (
            not isinstance(benchmark, dict)
            or not isinstance(provenance, dict)
            or not isinstance(override.get("benchmark_environment"), dict)
        ):
            raise ValueError(f"Missing forward timing benchmark context: {candidate}")
        original_timing = metadata.get("timing")
        if not isinstance(original_timing, dict):
            raise ValueError(
                f"Missing original timing for forward override: {candidate}"
            )
        count = original_timing.get("sample_count")
        counts = (
            count,
            fields["forward_timed_sample_count"],
            benchmark.get("sample_count"),
            benchmark.get("forward_timed_sample_count"),
        )
        if any(
            type(value) is not int or value < 1 or value != count for value in counts
        ):
            raise ValueError(f"Inconsistent forward timing sample counts: {candidate}")
        total, mean = fields["total_forward_seconds"], fields["mean_forward_ms"]
        if (
            any(
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
                for value in (total, mean)
            )
            or not math.isclose(mean, total * 1000 / count, rel_tol=1e-9, abs_tol=1e-9)
            or fields["forward_time_reason"] is not None
            or any(
                type(benchmark.get(key)) not in (int, float)
                or benchmark[key] != fields[key]
                for key in ("total_forward_seconds", "mean_forward_ms")
            )
        ):
            raise ValueError(
                f"Invalid or inconsistent forward timing measurements: {candidate}"
            )
        # 补充计时只覆盖前向指标。原推理的环境和流水线计时保留，
        # 补充计时的来源由 forward_timing.json 记录。
        timing = dict(original_timing, **fields, forward_benchmark=dict(provenance))
        return dict(result, metadata=dict(metadata, timing=timing))
    return result


def pixel_iou(manifest, payload, semantic_available):
    """在有效像素上按类别累积交集和并集，计算多类 mIoU 或二值前景 IoU。"""
    import numpy as np

    metrics = dict.fromkeys(("mIoU", "IoU"))
    reasons = {}
    gt = payload["ground_truth.json"]
    categories = manifest["categories"]
    class_ids = [int(c["id"]) for c in categories]
    intersections, unions = (dict.fromkeys(class_ids, 0), dict.fromkeys(class_ids, 0))
    sg = _class_regions(payload["semantic_ground_truth.json"])
    sp = _class_regions(payload["semantic_predictions.json"])
    valid_pixel_count = 0
    class_id_set = set(class_ids)
    if semantic_available:
        for im in gt["images"]:
            shape = (im["height"], im["width"])
            valid = decode_mask(im["valid_mask"])
            valid_pixel_count += int(valid.sum())
            actual, predicted = (sg.get(im["id"], {}), sp.get(im["id"], {}))
            for cid in (set(actual) | set(predicted)) & class_id_set:
                a, b = (
                    _union(actual.get(cid, []), shape),
                    _union(predicted.get(cid, []), shape),
                )
                intersections[cid] += int(np.count_nonzero(a & b & valid))
                unions[cid] += int(np.count_nonzero((a | b) & valid))
        per_class = {
            str(cid): intersections[cid] / unions[cid] if unions[cid] else None
            for cid in class_ids
        }
        # 二值任务报告前景 IoU。多类任务对并集非空的类别求均值。
        if manifest["task"] == "binary" or len(class_ids) == 1:
            metrics["IoU"] = per_class.get(str(manifest["foreground_id"]))
            reasons["mIoU"] = "Binary task reports foreground IoU."
            if metrics["IoU"] is None:
                reasons["IoU"] = "Foreground union is empty over all valid pixels."
        else:
            values = [v for v in per_class.values() if v is not None]
            metrics["mIoU"] = sum(values) / len(values) if values else None
            reasons["IoU"] = "Multiclass task reports mIoU."
            if not values:
                reasons["mIoU"] = "No class has a nonempty union."
    else:
        per_class = {}
        reasons.update(
            mIoU=manifest["metadata"].get("iou_reason")
            or "No pixel segmentation prediction and ground truth.",
            IoU="No binary pixel segmentation prediction and ground truth.",
        )
    return metrics, reasons, per_class, intersections, unions, valid_pixel_count


def native_instance_ap(manifest, payload):
    """在具备原生实例标注和带分数的预测时计算 COCO 实例 AP。"""
    native_metrics = dict.fromkeys(AP_KEYS)
    native_reasons = {}
    native_details = {
        "definition": "native_instance_mask_ap",
        "iou_type": "segm",
        "iou_thresholds": [round(0.5 + 0.05 * i, 2) for i in range(10)],
        "max_dets": [1, 10, 100],
        "use_categories": not manifest["class_agnostic"],
    }
    if manifest["ap_supported"]:
        native_metrics, log = _coco_mask_ap(
            payload["ground_truth.json"],
            payload["predictions.json"],
            use_categories=not manifest["class_agnostic"],
        )
        native_details["coco_summary"] = log
        native_reasons = {
            key: "No eligible non-crowd instance ground truth."
            for key, value in native_metrics.items()
            if value is None
        }
    else:
        native_reasons = {
            key: manifest.get("ap_reason")
            or "No native instance annotations and scored instance predictions."
            for key in AP_KEYS
        }
    return native_metrics, native_reasons, native_details


def score_predictions(path, manifest, payload, manifest_digest):
    """基于已导出的评测包计算分数、样本覆盖和所用评测口径。"""
    semantic_available = all(
        image["semantic_available"] for image in payload["ground_truth.json"]["images"]
    )
    metrics, reasons, per_class, intersections, unions, valid_pixel_count = pixel_iou(
        manifest, payload, semantic_available
    )
    native_metrics, native_reasons, native_details = native_instance_ap(
        manifest, payload
    )
    metrics.update(dict.fromkeys(AP_KEYS))
    if semantic_available and manifest["task"] != "unsupported":
        region_metrics, region_reasons, ap_details = _region_ap(manifest, payload)
        metrics.update(region_metrics)
        reasons.update(region_reasons)
    else:
        ap_details = {
            "definition": REGION_AP_DEFINITION,
            "metric_kind": "unavailable_without_pixel_masks",
        }
        reasons.update(
            {
                key: "No pixel segmentation masks; class-region Mask AP is not applicable. See box_metrics for supported layout tasks."
                for key in AP_KEYS
            }
        )
    result = {
        "schema_version": RESULT_SCHEMA,
        "status": "complete",
        "metrics": metrics,
        "metric_reasons": reasons,
        "metric_scale": "ratio [0,1]",
        "per_class_iou": per_class,
        "intersections": intersections,
        "unions": unions,
        "valid_pixel_count": valid_pixel_count,
        "coverage": {
            "evaluated_samples": manifest["evaluated_samples"],
            "expected_samples": manifest["expected_samples"],
            "scope": manifest["metadata"].get("scope", "full"),
        },
        "protocol": {
            "task": manifest["task"],
            "iou_aggregation": "global pixel intersections / global unions",
            "empty_union": "null, excluded from macro average",
            "ap": ap_details,
            "native_instance_ap": native_details,
        },
        "native_instance_metrics": native_metrics,
        "native_instance_metric_reasons": native_reasons,
        "bundle": str(path.resolve()),
        "bundle_manifest_sha256": manifest_digest,
        "metadata": manifest["metadata"],
    }

    return result


def evaluate_bundle(path, output=None):
    """直接对现有评测包计算指标，并按需写出报告。"""
    path = Path(path)
    manifest, digest = read_manifest(path)
    result = score_predictions(path, manifest, read_payload(path), digest)
    result = _apply_forward_timing_override(result, path, output)
    if output is not None:
        write_json(output, result)
    return result


def select_current_bundle(model, result, explicit_bundle):
    """定位所选模型的评测包，读取清单并返回其来源标识。"""
    bundle = (
        project_path(explicit_bundle) if explicit_bundle else result / "coco_bundle"
    )
    if not bundle.resolve().is_relative_to(result):
        raise ValueError("Bundle must belong to the selected model/result")
    if any(path.is_symlink() for path in (bundle, *bundle.parents)):
        raise ValueError("Bundle path must not use symlinks")
    manifest, digest = read_manifest(bundle)
    metadata = manifest["metadata"]
    if metadata.get("model_id") != model.name:
        raise ValueError("Bundle model identity mismatch")
    return bundle, manifest, digest


def reusable_result(result, manifest, digest):
    """核对旧报告的版本、评测口径、输入标识、覆盖范围和指标，判断能否复用。"""
    try:
        if (
            result.get("status") != "complete"
            or result.get("schema_version") != RESULT_SCHEMA
            or result.get("bundle_manifest_sha256") != digest
            or result.get("protocol", {}).get("ap", {}).get("definition")
            != REGION_AP_DEFINITION
        ):
            return None
        identity_keys = (
            "model_id",
            "run_id",
            "source_manifest_sha256",
            "dataset",
            "splits",
            "seed",
            "scope",
        )
        metadata = result.get("metadata", {})
        if any(
            metadata.get(key) != manifest["metadata"].get(key) for key in identity_keys
        ):
            return None
        coverage = result.get("coverage", {})
        if any(
            coverage.get(key) != manifest[key]
            for key in ("expected_samples", "evaluated_samples")
        ):
            return None
        metrics = result.get("metrics", {})
        if metrics.keys() != set(METRIC_KEYS):
            return None
        if any(
            value is not None
            and (type(value) not in (int, float) or not 0 <= value <= 1)
            for value in metrics.values()
        ):
            return None
        return result
    except (TypeError, AttributeError):
        return None


def score_model(model, result, args):
    """按参数复用已有报告、显示评测计划或直接读取评测包评分。"""
    bundle, manifest, digest = select_current_bundle(model, result, args.bundle)
    output = result / "results.json"
    if output.is_symlink():
        raise ValueError("Result summary must not be a symlink")
    previous = None
    if not args.force and output.is_file():
        try:
            saved_result = read_object(output)
        except (OSError, ValueError):
            saved_result = {}
        previous = reusable_result(saved_result, manifest, digest)

    row = {
        "bundle": str(bundle),
        "output": str(output),
        "samples": manifest["evaluated_samples"],
    }
    if previous is not None:
        row.update(status="reused", metrics=previous["metrics"])
    elif args.dry_run:
        row["status"] = "planned"
    else:
        result = score_predictions(bundle, manifest, read_payload(bundle), digest)
        result = _apply_forward_timing_override(result, bundle)
        result["bundle"] = os.path.relpath(bundle, model)
        write_json(output, result)
        row.update(status="complete", metrics=result["metrics"])
    return row


def evaluation_parser():
    """定义评测包选择、计划预览和重新评分的命令行选项。"""
    parser = argparse.ArgumentParser(
        description="Score segmentation COCO bundles on CPU."
    )
    add_model_arguments(parser)
    parser.add_argument(
        "--bundle", help="COCO bundle for a single model. Relative to the project root."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute metrics. Matching results are reused by default.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the planned evaluation without reading the annotation and prediction files.",
    )
    return parser


def main(argv=None):
    """解析评测参数，定位模型的结果目录并输出本次评分状态。"""
    parser = evaluation_parser()
    args = parser.parse_args(argv)
    try:
        _, _, model, result = resolve_run(args)
        if args.bundle:
            bundle = project_path(args.bundle)
            if not bundle.is_relative_to(result) or bundle == result:
                raise ValueError("Bundle must belong to the selected model/result")
            if args.result_dir is None:
                result = bundle.parent
            elif bundle.parent != result:
                raise ValueError("--bundle must be in the selected --result-dir")
        status = score_model(model, result, args)
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(
        json.dumps({"model_id": model.name, **status}, ensure_ascii=False), flush=True
    )


if __name__ == "__main__":
    main()
