import json
import re
import time


def run(ctx):
    MODEL_DIR = ctx.weights
    TEST_DIR = ctx.data
    RUN_DIR = ctx.run
    run_dir = ctx.run
    OUTPUT_DIR = ctx.run.parent
    contract = ctx.contract
    limit = 10 if ctx.phase == "smoke" else None
    BATCH_SIZE = 8
    import torch
    from PIL import Image
    from transformers import pipeline

    assert torch.cuda.is_available(), "当前内核无法使用 CUDA"
    assert (MODEL_DIR / "config.json").is_file(), f"缺少模型配置：{MODEL_DIR}"
    assert TEST_DIR.is_dir(), f"测试集路径不存在：{TEST_DIR}"
    assert BATCH_SIZE > 0, "批大小必须为正整数"

    classifier = pipeline(task="image-classification", model=str(MODEL_DIR), device=0)
    label2id = {name: int(index) for name, index in classifier.model.config.label2id.items()}
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    records = []
    unmatched = []
    for folder in sorted(TEST_DIR.iterdir()):
        if not folder.is_dir():
            continue
        breed = re.sub(r"^\d+\.", "", folder.name)
        if breed not in label2id:
            unmatched.append(folder.name)
            continue
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in extensions:
                records.append((path, label2id[breed]))

    assert not unmatched, f"这些文件夹无法映射到模型标签：{unmatched}"
    assert records, "测试目录中没有找到图片"
    print("测试样本数：", len(records))
    print("模型类别数：", len(label2id))
    print("评测批大小：", BATCH_SIZE)
    print("设备：", classifier.device)


    def load_images(batch):
        images = []
        for path, _ in batch:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        return images


    records = records[:limit]
    warm_images = load_images(records[:BATCH_SIZE])
    for _ in range(3):
        classifier(warm_images, batch_size=BATCH_SIZE, top_k=1)
    torch.cuda.synchronize()
    del warm_images

    timing = {"forward_seconds": 0.0, "start": None}


    def before_forward(module, args):
        torch.cuda.synchronize()
        timing["start"] = time.perf_counter()


    def after_forward(module, args, output):
        torch.cuda.synchronize()
        timing["forward_seconds"] += time.perf_counter() - timing["start"]


    correct = 0
    predictions = []
    before_handle = classifier.model.register_forward_pre_hook(before_forward)
    after_handle = classifier.model.register_forward_hook(after_forward)
    try:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        total_start = time.perf_counter()
        for offset in range(0, len(records), BATCH_SIZE):
            batch = records[offset:offset + BATCH_SIZE]
            images = load_images(batch)
            outputs = classifier(images, batch_size=BATCH_SIZE, top_k=1)
            for (path, target_id), output in zip(batch, outputs, strict=True):
                prediction = output[0]
                predicted_id = label2id[prediction["label"]]
                correct += int(predicted_id == target_id)
                predictions.append({
                    "file": str(path), "true_id": target_id,
                    "predicted_id": predicted_id, "predicted_label": prediction["label"],
                    "score": float(prediction["score"]),
                })
            del images, outputs
        torch.cuda.synchronize()
        total_seconds = time.perf_counter() - total_start
        peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    finally:
        before_handle.remove()
        after_handle.remove()

    samples = len(records)
    forward_seconds = timing["forward_seconds"]
    if len(predictions) != samples or forward_seconds <= 0:
        raise RuntimeError("预测数量或前向计时异常")

    results = {
        "model": "Pavarissy/ConvNextV2-large-DogBreed",
        "dataset": "Udacity dogImages/test",
        "test_dir": str(TEST_DIR.resolve()),
        "samples": samples,
        "batch_size": BATCH_SIZE,
        "correct": correct,
        "accuracy": correct / samples,
        "total_seconds": total_seconds,
        "inference_seconds": forward_seconds,
        "non_inference_seconds": total_seconds - forward_seconds,
        "end_to_end_images_per_second": samples / total_seconds,
        "forward_images_per_second": samples / forward_seconds,
        "average_end_to_end_ms_per_image": total_seconds * 1000 / samples,
        "pytorch_peak_allocated_MiB": peak_mib,
        "measurement": "HF pipeline; warm evaluation; forward hooks with CUDA synchronization",
    }

    annotation = {
        "schema": "model-eval/classification-annotations/v1",
        "categories": [
            {"id": index, "name": name}
            for name, index in sorted(label2id.items(), key=lambda pair: pair[1])
        ],
        "samples": [
            {"sample_id": path.relative_to(TEST_DIR).as_posix(), "label": target}
            for path, target in records
        ],
    }
    for row, sample in zip(predictions, annotation["samples"], strict=True):
        row["sample_id"] = sample["sample_id"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for filename, payload in [
        ("results.json", results),
        ("predictions.json", predictions),
        ("classification_annotations.json", annotation),
    ]:
        (RUN_DIR / filename).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    print("本次结果目录：", RUN_DIR)
    print(json.dumps(results, ensure_ascii=False, indent=2))

    pred_path = run_dir / "predictions.json"
    gt_path = run_dir / "classification_annotations.json"
    native_rows = contract["read"](pred_path)
    annotation = contract["read"](gt_path)
    summary = contract["read"](run_dir / "results.json")
    targets = {sample["sample_id"]: sample["label"] for sample in annotation["samples"]}
    if len(native_rows) != summary["samples"] or any(
        targets.get(row["sample_id"]) != row["true_id"] for row in native_rows
    ):
        raise ValueError("逐样本预测与本次评测标签或样本数量不一致")

    predictions = [
        {"sample_id": row["sample_id"], "prediction": row["predicted_id"],
         "topk": [row["predicted_id"]], "scores": [row["score"]]}
        for row in native_rows
    ]
    metadata = {
        "model": {"model_id": summary["model"]},
        "dataset": {"name": summary["dataset"], "path": summary["test_dir"], "split": "test"},
        "qualification": "independent_udacity_dogimages_test",
        "limitations": ["Original Pavarissy evaluation split unverified.", "Native pipeline exported top-1."],
        "selection": {"scored_images": summary["samples"]},
        "conversion": {"ranking": "native_top1", "score_type": "native_pipeline_score"},
        "source": {
            "predictions": {"path": str(pred_path), "sha256": contract["file_hash"](pred_path)},
            "ground_truth": {"path": str(gt_path), "sha256": contract["file_hash"](gt_path)},
        },
    }

    bundle = run_dir / "score_classification"
    if bundle.exists():
        saved_gt, saved_pred, saved_protocol = contract["load_bundle"](bundle)
        if (saved_gt != annotation or saved_pred != predictions
                or saved_protocol.get("source") != metadata["source"]):
            raise ValueError(f"已有评分包与当前运行结果不一致：{bundle}")
    else:
        contract["publish"](bundle, annotation, predictions, dict(metadata, phase=ctx.phase))
