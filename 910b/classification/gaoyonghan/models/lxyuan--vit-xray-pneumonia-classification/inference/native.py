from pathlib import Path
from collections import Counter
from pathlib import PurePosixPath

SPLIT_FILES = {
    "test": ("test.zip", 582),
    "validation": ("valid.zip", 1165),
}
CLASS_NAMES = {"normal", "pneumonia"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

def read_samples(archive, label_to_id, expected_count):
    samples = []
    for entry in sorted(archive.infolist(), key=lambda item: item.filename):
        path = PurePosixPath(entry.filename)
        if entry.is_dir() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if any(part.startswith(".") or part == "__MACOSX" for part in path.parts):
            continue
        class_name = path.parent.name.strip().casefold()
        if class_name not in label_to_id:
            raise ValueError(f"图片的父目录应为 NORMAL 或 PNEUMONIA：{entry.filename}")
        samples.append({"sample_id": entry.filename, "label": label_to_id[class_name]})

    if len(samples) != expected_count:
        raise ValueError(f"ZIP 中找到 {len(samples)} 张图，所选划分应有 {expected_count} 张。")
    if len({sample["sample_id"] for sample in samples}) != len(samples):
        raise ValueError("ZIP 中存在重复的图片路径。")
    if {sample["label"] for sample in samples} != set(label_to_id.values()):
        raise ValueError("ZIP 中缺少一个分类目录。")
    return samples


def run(ctx):
    DATASET_ID = "keremberke/chest-xray-classification"
    MODEL_ID = ctx.model_id
    MODEL_DIR = ctx.weights
    DATA_DIR = ctx.data
    RUN_DIR = ctx.run
    run_dir = ctx.run
    OUTPUT_DIR = ctx.run.parent
    contract = ctx.contract
    limit = 10 if ctx.phase == "smoke" else None
    SPLIT = ctx.split
    BATCH_SIZE = 1
    LIMIT = limit
    import time
    from zipfile import ZipFile

    import torch
    from PIL import Image
    from tqdm.auto import tqdm
    from transformers import AutoImageProcessor, AutoModelForImageClassification, pipeline

    if SPLIT not in SPLIT_FILES:
        raise ValueError(f"SPLIT 必须为以下选项之一：{list(SPLIT_FILES)}")
    if BATCH_SIZE < 1 or (LIMIT is not None and LIMIT < 1):
        raise ValueError("BATCH_SIZE 和 LIMIT 必须为正整数，LIMIT 也可以是 None。")
    zip_name, expected_count = SPLIT_FILES[SPLIT]
    data_zip = DATA_DIR / zip_name
    for path in (data_zip, MODEL_DIR / "config.json", MODEL_DIR / "preprocessor_config.json"):
        if not path.is_file():
            raise FileNotFoundError(path)
    id_to_label = {
        int(index): name
        for index, name in contract["read"](MODEL_DIR / "config.json")["id2label"].items()
    }
    label_to_id = {name.strip().casefold(): index for index, name in id_to_label.items()}
    if sorted(id_to_label) != [0, 1] or set(label_to_id) != CLASS_NAMES:
        raise ValueError(f"模型应包含 NORMAL 和 PNEUMONIA 两类：{id_to_label}")

    device = torch.device(ctx.device)
    predictions = []
    with ZipFile(data_zip) as archive:
        samples = read_samples(archive, label_to_id, expected_count)
        if LIMIT:
            indices = [sample for label in sorted(id_to_label)
                       for sample in [row for row in samples if row["label"] == label][:LIMIT // len(id_to_label)]]
            selection = {row["sample_id"] for row in indices}
            samples = [row for row in samples if row["sample_id"] in selection]
        counts = Counter(id_to_label[sample["label"]] for sample in samples)
        print("样本分布", dict(counts))

        processor = AutoImageProcessor.from_pretrained(
            MODEL_DIR, local_files_only=True, use_fast=False
        )
        model = AutoModelForImageClassification.from_pretrained(MODEL_DIR, local_files_only=True)
        classifier = pipeline(
            "image-classification",
            model=model.eval(),
            image_processor=processor,
            device=device,
            function_to_apply="softmax",
        )

        forward_seconds = forward_start = 0.0

        def begin_forward(_model, _args):
            nonlocal forward_start
            torch.npu.synchronize(device)
            forward_start = time.perf_counter()

        def end_forward(_model, _args, _output):
            nonlocal forward_seconds
            torch.npu.synchronize(device)
            forward_seconds += time.perf_counter() - forward_start

        pre = model.register_forward_pre_hook(begin_forward)
        post = model.register_forward_hook(end_forward)
        torch.npu.synchronize(device)
        start = time.perf_counter()
        with torch.inference_mode():
            for offset in tqdm(range(0, len(samples), BATCH_SIZE), desc=f"胸片 {SPLIT}"):
                batch = samples[offset:offset + BATCH_SIZE]
                images = []
                for sample in batch:
                    with archive.open(sample["sample_id"]) as raw, Image.open(raw) as image:
                        images.append(image.copy())

                outputs = classifier(images, batch_size=BATCH_SIZE, top_k=len(id_to_label))
                for sample, ranked in zip(batch, outputs, strict=True):
                    predictions.append({"sample_id": sample["sample_id"], "ranking": ranked})

        torch.npu.synchronize(device)
        elapsed = time.perf_counter() - start
        pre.remove()
        post.remove()

    annotation = {
        "schema": "model-eval/classification-annotations/v1",
        "categories": [{"id": index, "name": name} for index, name in sorted(id_to_label.items())],
        "samples": samples,
    }
    summary = {
        "model": {"model_id": MODEL_ID, "path": str(MODEL_DIR.resolve())},
        "dataset": {
            "name": DATASET_ID, "config": "full", "split": SPLIT, "path": str(data_zip.resolve()),
        },
        "samples": len(samples),
        "split_size": expected_count,
        "limit": LIMIT,
        "batch_size": BATCH_SIZE,
        "device": str(device),
        "device_name": torch.npu.get_device_name(device),
        "total_seconds": elapsed,
        "forward_seconds": forward_seconds,
        "end_to_end_images_per_second": len(samples) / elapsed,
        "measurement": "ZIP reads, image decoding, pipeline preprocessing, inference and prediction capture",
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = ctx.run
    contract["write"](run_dir / "native_predictions.json", predictions)
    contract["write"](run_dir / "classification_annotations.json", annotation)
    contract["write"](run_dir / "results.json", summary)
    RUN_DIR = run_dir
    print("本次推理结果", RUN_DIR)


    run_dir = Path(RUN_DIR).resolve()
    gt_path = run_dir / "classification_annotations.json"
    native_path = run_dir / "native_predictions.json"
    annotation = contract["read"](gt_path)
    native = contract["read"](native_path)
    summary = contract["read"](run_dir / "results.json")
    label_to_id = {row["name"].strip().casefold(): row["id"] for row in annotation["categories"]}
    if len(native) != summary["samples"]:
        raise ValueError("逐样本预测数量与推理汇总不一致。")

    predictions = []
    for row in native:
        ranked = row["ranking"]
        if len(ranked) != len(label_to_id):
            raise ValueError(f"模型返回的类别数有误：{row['sample_id']}")
        ids = [label_to_id[item["label"].strip().casefold()] for item in ranked]
        predictions.append({
            "sample_id": row["sample_id"], "prediction": ids[0], "topk": ids,
            "scores": [float(item["score"]) for item in ranked],
        })

    source = {
        "predictions": {"path": str(native_path), "sha256": contract["file_hash"](native_path)},
        "ground_truth": {"path": str(gt_path), "sha256": contract["file_hash"](gt_path)},
    }
    metadata = {
        "model": summary["model"],
        "dataset": summary["dataset"],
        "qualification": "smoke_test_subset" if summary["limit"] is not None else "full_local_split",
        "selection": {
            "scored_images": summary["samples"],
            "split_size": summary["split_size"],
            "limit": summary["limit"],
        },
        "conversion": {"ranking": "native_pipeline_order", "score_type": "native_pipeline_score"},
        "limitations": [
            "Local ZIP paths and parent folder labels supply ground truth.",
            "The pipeline evaluation does not reproduce the Trainer validation transform.",
        ],
        "source": source,
    }

    bundle = run_dir / "score_classification"
    if bundle.exists():
        saved_gt, saved_predictions, saved_protocol = contract["load_bundle"](bundle)
        if (saved_gt != annotation or saved_predictions != predictions
                or any(saved_protocol.get(key) != value for key, value in metadata.items())):
            raise ValueError(f"已有评分包与本次输入不一致：{bundle}")
    else:
        contract["publish"](bundle, annotation, predictions, dict(metadata, phase=ctx.phase))
