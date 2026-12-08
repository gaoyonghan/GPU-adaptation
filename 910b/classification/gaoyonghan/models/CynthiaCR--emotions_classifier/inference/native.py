import numpy as np
from PIL import Image


def prepare_image(path):
    # The published dataset contains square 96 px images. Keras CenterCrop
    # upsamples these to 224 px using bilinear half-pixel coordinates.
    with Image.open(path) as img:
        rgb = np.asarray(img.convert('RGB'), dtype=np.float32)
    if rgb.shape != (96, 96, 3):
        raise ValueError(f'Unexpected Visual_Emotional_Analysis image size: {path}, {rgb.shape}')
    coords = np.maximum((np.arange(224, dtype=np.float32) + .5) * np.float32(96 / 224) - .5, 0)
    lo = coords.astype(np.int32)
    hi = np.minimum(lo + 1, 95)
    w = (coords - lo.astype(np.float32))[:, None]
    rows = rgb[:, lo] + (rgb[:, hi] - rgb[:, lo]) * w
    resized = rows[lo] + (rows[hi] - rows[lo]) * w[:, None]
    return (resized * np.float32(1 / 127.5) - 1).T


from pathlib import Path
import sys
import os
from collections import Counter


def run(ctx):
    MODEL_ID = ctx.model_id
    SOURCE_MODEL_DIR = ctx.weights
    DATA_DIR = ctx.data
    RUN_DIR = ctx.run
    OUTPUT_DIR = ctx.run.parent
    contract = ctx.contract
    limit = 10 if ctx.phase == "smoke" else None
    DATASET_ID = "FastJobs/Visual_Emotional_Analysis"
    PT_MODEL_DIR = SOURCE_MODEL_DIR / "converted_pt"
    DEVICE, BATCH_SIZE, SEED = ctx.device, 16, 42
    import hashlib

    CLASS_NAMES = ("anger", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise")
    DATASET_REVISION = "31541d6df6c2f5e0b29f0d434327cf02defa83c7"
    EXPECTED_PATHS_SHA256 = "a7b19df95ea7b69335ecb6e39d90d823984fb806f3c706165715fd2300384737"
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"找不到图片目录：{DATA_DIR}")
    config = contract["read"](SOURCE_MODEL_DIR / "config.json")
    id_to_label = {int(index): name for index, name in config["id2label"].items()}
    if tuple(id_to_label.get(index) for index in range(8)) != CLASS_NAMES or len(id_to_label) != 8:
        raise ValueError(f"本地配置与 NV 笔记本中的模型标签映射不一致：{id_to_label}")
    label_to_id = {name: index for index, name in id_to_label.items()}

    paths_by_class = {name: [] for name in CLASS_NAMES}
    for path in DATA_DIR.rglob("*"):
        if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
            continue
        relative = path.relative_to(DATA_DIR)
        if any(part.startswith(".") or part == "__MACOSX" for part in relative.parts):
            continue
        if len(relative.parts) != 2 or relative.parts[0] not in paths_by_class:
            raise ValueError(f"预期目录结构为 Dataset/类别/图片，发现：{relative}")
        paths_by_class[relative.parts[0]].append(relative.as_posix())

    counts = {label: len(paths) for label, paths in paths_by_class.items()}
    if any(count != 100 for count in counts.values()):
        raise ValueError(f"需要 8 类、每类 100 张，共 800 张。当前：{counts}")
    all_ids = sorted(sample_id for paths in paths_by_class.values() for sample_id in paths)
    paths_sha256 = hashlib.sha256("\n".join(all_ids).encode("utf-8")).hexdigest()
    if paths_sha256 != EXPECTED_PATHS_SHA256:
        raise ValueError(f"图片路径清单与发布版本 {DATASET_REVISION} 不符。请确认 DATA_DIR 指向原 Dataset 目录。")


    def split_key(sample_id):
        return hashlib.sha256(f"{SEED}:{sample_id}".encode("utf-8")).hexdigest(), sample_id


    selected_ids = {
        sample_id
        for paths in paths_by_class.values()
        for sample_id in sorted(paths, key=split_key)[:20]
    }
    records = [
        {
            "sample_id": sample_id,
            "label": label_to_id[sample_id.split("/", 1)[0]],
            "partition": "evaluation" if sample_id in selected_ids else "remaining",
            "sha256": contract["file_hash"](DATA_DIR / sample_id),
        }
        for sample_id in all_ids
    ]
    selected = [row for row in records if row["partition"] == "evaluation"]
    selected_counts = Counter(id_to_label[row["label"]] for row in selected)
    if len(selected) != 160 or dict(selected_counts) != dict.fromkeys(CLASS_NAMES, 20):
        raise RuntimeError(f"评测划分不满足每类 20 张：{selected_counts}")

    manifest = {
        "dataset_id": DATASET_ID,
        "reference_revision": DATASET_REVISION,
        "relative_paths_sha256": paths_sha256,
        "seed": SEED,
        "method": "Within each class sort by SHA256(UTF-8(seed + ':' + POSIX-relative-path)), then by path; take first 20",
        "total_count": 800,
        "evaluation_count": 160,
        "remaining_count": 640,
        "class_counts": counts,
        "evaluation_class_counts": dict(selected_counts),
        "samples": records,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if limit:
        selected = selected[:limit]
        manifest["smoke_sample_ids"] = [row["sample_id"] for row in selected]
    manifest_path = RUN_DIR / "split_manifest.json"
    contract["write"](manifest_path, manifest)
    print("评测划分", dict(selected_counts), "共 160 张")
    print("清单", manifest_path)


    import time
    conversion = contract['read'](PT_MODEL_DIR / 'conversion.json')
    for name, digest in conversion['source_sha256'].items():
        if contract['file_hash'](SOURCE_MODEL_DIR / name) != digest:
            raise ValueError(f'Source checkpoint mismatch: {name}')
    if contract['file_hash'](PT_MODEL_DIR / 'model.safetensors') != conversion['converted_sha256']:
        raise ValueError('Converted checkpoint checksum mismatch')
    start = time.perf_counter()
    pixels = np.stack([prepare_image(DATA_DIR / row['sample_id']) for row in selected])
    np.save(RUN_DIR / 'pixel_values.npy', pixels, allow_pickle=False)
    contract['write'](RUN_DIR / 'preprocessing.json', {
        'cpu_preprocess_seconds': time.perf_counter() - start, 'samples': len(selected),
        'implementation': 'numpy; verified against original Keras tensors on 160 evaluation images',
    })
    import torch
    import torch_npu
    from transformers import AutoModelForImageClassification

    if not torch.npu.is_available():
        raise RuntimeError("Ascend NPU unavailable")
    device = torch.device(DEVICE)
    if device.type != "npu" or device.index is None:
        raise ValueError("DEVICE must name exactly one NPU (npu:x)")
    torch.npu.set_device(device)

    if pixels.shape != (len(selected), 3, 224, 224) or pixels.dtype != np.float32:
        raise ValueError(f"预处理张量异常：{pixels.shape}, {pixels.dtype}")
    model = AutoModelForImageClassification.from_pretrained(
        PT_MODEL_DIR, local_files_only=True, use_safetensors=True,
    ).to(device).eval()
    if {int(index): name for index, name in model.config.id2label.items()} != id_to_label:
        raise ValueError("派生模型的标签映射和原始模型不一致。")

    with torch.inference_mode():
        warm_pixels = torch.from_numpy(pixels[:BATCH_SIZE]).to(device)
        for _ in range(3):
            model(pixel_values=warm_pixels)
        torch.npu.synchronize(device)
        del warm_pixels
        torch.npu.reset_peak_memory_stats(device)

        predictions = []
        forward_seconds = 0.0
        start = time.perf_counter()
        for offset in range(0, len(selected), BATCH_SIZE):
            batch = selected[offset:offset + BATCH_SIZE]
            batch_pixels = torch.from_numpy(pixels[offset:offset + len(batch)]).to(device)
            torch.npu.synchronize(device)

            forward_start = time.perf_counter()
            logits = model(pixel_values=batch_pixels).logits
            torch.npu.synchronize(device)
            forward_seconds += time.perf_counter() - forward_start

            logits = logits.float().cpu()
            if not torch.isfinite(logits).all():
                raise ValueError("推理输出存在非有限值。")
            ranking = logits.argsort(dim=1, descending=True, stable=True)
            ranked_scores = logits.gather(1, ranking).tolist()
            for row, ids, scores in zip(batch, ranking.tolist(), ranked_scores, strict=True):
                predictions.append({
                    "sample_id": row["sample_id"], "prediction": ids[0], "topk": ids, "scores": scores,
                })
            del batch_pixels, logits
        total_seconds = time.perf_counter() - start
        peak_mib = torch.npu.max_memory_allocated(device) / (1024 ** 2)

    annotation = {
        "schema": "model-eval/classification-annotations/v1",
        "categories": [{"id": index, "name": name} for index, name in sorted(id_to_label.items())],
        "samples": [{"sample_id": row["sample_id"], "label": row["label"]} for row in selected],
    }
    pred_path = RUN_DIR / "native_predictions.json"
    gt_path = RUN_DIR / "classification_annotations.json"
    contract["write"](pred_path, predictions)
    contract["write"](gt_path, annotation)
    correct = sum(pred["prediction"] == row["label"] for pred, row in zip(predictions, selected, strict=True))
    conversion_path = PT_MODEL_DIR / "conversion.json"
    contract["write"](RUN_DIR / "conversion.json", contract["read"](conversion_path))
    preprocess = contract["read"](RUN_DIR / "preprocessing.json")
    contract["write"](RUN_DIR / "results.json", {
        "model": MODEL_ID,
        "dataset": DATASET_ID,
        "samples": len(predictions),
        "accuracy": correct / len(predictions),
        "batch_size": BATCH_SIZE,
        "device": str(device),
        "device_name": torch.npu.get_device_name(device),
        "torch_version": str(torch.__version__),
        "python": sys.executable,
        "cpu_preprocess_seconds": preprocess["cpu_preprocess_seconds"],
        "prepared_input_loop_seconds": total_seconds,
        "inference_seconds": forward_seconds,
        "forward_images_per_second": len(predictions) / forward_seconds,
        "pytorch_peak_allocated_MiB": peak_mib,
        "measurement": "Three warmups excluded; synchronized forwards; prepared-input loop includes transfer and prediction capture.",
    })
    print("完成 NPU 推理", len(predictions), "张")
    print("结果目录", RUN_DIR)

    gt_path = RUN_DIR / "classification_annotations.json"
    pred_path = RUN_DIR / "native_predictions.json"
    manifest_path = RUN_DIR / "split_manifest.json"
    annotation = contract["read"](gt_path)
    predictions = contract["read"](pred_path)
    split = contract["read"](manifest_path)
    model_conversion = contract["read"](RUN_DIR / "conversion.json")
    expected_gt = [
        {"sample_id": row["sample_id"], "label": row["label"]}
        for row in split["samples"] if row["partition"] == "evaluation"
    ]
    if annotation["samples"] != expected_gt[:limit] or len(expected_gt) != 160:
        raise ValueError("EVA 真值必须与保存的 160 张评测清单一致。")

    source = {
        name: {"path": str(path), "sha256": contract["file_hash"](path)}
        for name, path in (("predictions", pred_path), ("ground_truth", gt_path), ("split_manifest", manifest_path))
    }
    metadata = {
        "model": {"model_id": MODEL_ID, "conversion": model_conversion},
        "dataset": {"name": DATASET_ID, "split": "fixed_stratified_160_of_800",
                    "revision": split["reference_revision"], "seed": split["seed"]},
        "qualification": "fixed_local_subset_training_overlap_unknown",
        "limitations": ["Original NV sample membership and overlap with model training data are unknown."],
        "selection": {"scored_images": len(predictions), "total_images": 800, "full_split_samples_per_class": 20},
        "conversion": {"ranking": "descending_logits_ties_use_model_class_order", "score_type": "logit"},
        "source": source,
    }
    bundle = RUN_DIR / "score_classification"
    if bundle.exists():
        saved_gt, saved_pred, saved_protocol = contract["load_bundle"](bundle)
        if saved_gt != annotation or saved_pred != predictions or saved_protocol.get("source") != source:
            raise ValueError(f"已有评分包与当前结果不一致：{bundle}")
    else:
        contract["publish"](bundle, annotation, predictions, dict(metadata, phase=ctx.phase))
