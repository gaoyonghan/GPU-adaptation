from pathlib import Path
import sys
import json


def run(ctx):
    ZIP_PATH = ctx.data
    run_dir = ctx.run
    contract = ctx.contract
    limit = 10 if ctx.phase == "smoke" else None
    import importlib.util

    model_dir = ctx.weights
    pipeline_path = model_dir / "pipeline.py"

    if not pipeline_path.is_file():
        raise FileNotFoundError(f"缺少作者 pipeline 文件：{pipeline_path}")

    sys.path.insert(0, str(model_dir))

    spec = importlib.util.spec_from_file_location(
        "sumsub_author_pipeline", pipeline_path
    )
    author_pipeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(author_pipeline)

    pipe = author_pipeline.PreTrainedPipeline(str(model_dir))

    print("作者标签：", pipe.id2label)
    print("当前设备：", next(pipe.model.parameters()).device)
    import io
    import time
    import zipfile

    import torch
    from PIL import Image
    from tqdm.auto import tqdm

    if not torch.cuda.is_available():
        raise RuntimeError("请使用能够访问 NVIDIA GPU 的 EVAL 内核")
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(ZIP_PATH)

    label_to_id = {str(label): int(class_id) for class_id, label in pipe.id2label.items()}
    if len(label_to_id) != 2 or "by human" not in label_to_id:
        raise ValueError(f"Sumsub 标签空间异常：{pipe.id2label}")
    human_id = label_to_id["by human"]
    prediction_rows = []

    # 保留作者原函数，以便测试结束后恢复。
    original_transform = pipe.tfm
    original_forward = pipe.model.forward
    original_device = next(pipe.model.parameters()).device
    original_training = pipe.model.training

    device = torch.device("cuda:0")

    # 作者预处理完成后，只增加设备传输。
    def gpu_transform(image):
        return original_transform(image).to(device)


    timing = {"seconds": 0.0, "calls": 0}

    def timed_forward(*args, **kwargs):
        torch.cuda.synchronize()
        start = time.perf_counter()

        output = original_forward(*args, **kwargs)

        torch.cuda.synchronize()
        timing["seconds"] += time.perf_counter() - start
        timing["calls"] += 1
        return output

    correct = 0
    processed = 0
    results = None

    try:
        pipe.model.to(device)
        pipe.model.eval()
        pipe.tfm = gpu_transform
        with zipfile.ZipFile(ZIP_PATH) as archive:
            names = sorted(
                name for name in archive.namelist()
                if name.startswith("val2017/")
                and Path(name).suffix.lower() in {".jpg", ".jpeg", ".png"}
            )

            assert len(names) == 5000, f"验证集图片数量异常：{len(names)}"
            if len(set(names)) != len(names):
                raise ValueError("COCO ZIP 存在重复的样本路径")
            names = names[:limit]
            annotation = {
                "schema": "model-eval/classification-annotations/v1",
                "categories": [
                    {"id": class_id, "name": label}
                    for label, class_id in sorted(label_to_id.items(), key=lambda pair: pair[1])
                ],
                "samples": [{"sample_id": name, "label": human_id} for name in names],
            }
            print("评估图片数：", len(names))
            print("设备：", device)
            print("批大小：1")

            # 预热，不计入正式耗时。
            with Image.open(io.BytesIO(archive.read(names[0]))) as image:
                warm_image = image.convert("RGB")

            with torch.inference_mode():
                for _ in range(3):
                    pipe(warm_image)

            del warm_image
            torch.cuda.synchronize()

            # 包装作者直接调用的 forward。
            pipe.model.forward = timed_forward
            torch.cuda.reset_peak_memory_stats()

            progress = tqdm(total=len(names), desc="COCO 评估")
            torch.cuda.synchronize()
            total_start = time.perf_counter()

            with torch.inference_mode():
                for name in names:
                    # ZIP 读取、解码、预处理均计入全流程。
                    with Image.open(io.BytesIO(archive.read(name))) as image:
                        output = pipe(image.convert("RGB"))

                    # 按作者返回的标签和分数排序，同分时保留返回顺序，与 max 的选择一致。
                    ranked = sorted(output, key=lambda item: item["score"], reverse=True)
                    topk = [label_to_id[item["label"]] for item in ranked]
                    if len(topk) != len(label_to_id) or set(topk) != set(label_to_id.values()):
                        raise ValueError(f"{name} 的模型输出缺少类别或包含重复类别")
                    prediction_rows.append({
                        "sample_id": name,
                        "prediction": topk[0],
                        "topk": topk,
                        "scores": [float(item["score"]) for item in ranked],
                    })
                    correct += int(topk[0] == human_id)
                    processed += 1
                    progress.update(1)

            torch.cuda.synchronize()
            total_seconds = time.perf_counter() - total_start
            peak_mib = torch.cuda.max_memory_allocated() / 1024**2
            progress.close()

            if timing["calls"] != processed or processed != len(names):
                raise RuntimeError("评测样本数量或前向调用数量异常")

            forward_seconds = timing["seconds"]
            results = {
                "model": "Sumsub/Sumsub-ffs-synthetic-1.0_mj_200",
                "dataset": "COCO val2017",
                "samples": processed,
                "batch_size": 1,
                "correct": correct,
                "accuracy": correct / processed,
                "total_seconds": total_seconds,
                "inference_seconds": forward_seconds,
                "non_inference_seconds": total_seconds - forward_seconds,
                "end_to_end_images_per_second": processed / total_seconds,
                "forward_images_per_second": processed / forward_seconds,
                "average_end_to_end_ms_per_image":
                    total_seconds * 1000 / processed,
                "pytorch_peak_allocated_MiB": peak_mib,
                "measurement":
                    "author pipeline; GPU; inference_mode; warm; "
                    "synchronized forward wrapper; images read from ZIP; "
                    "end-to-end timing includes prediction capture in memory",
            }

    finally:
        pipe.model.forward = original_forward
        pipe.tfm = original_transform
        pipe.model.to(original_device)
        pipe.model.train(original_training)

    # 每次完整推理建立独立目录，以便重新评分时引用对应预测。
    run_dir = ctx.run
    contract["write"](run_dir / "results.json", results)
    contract["write"](run_dir / "native_predictions.json", prediction_rows)
    contract["write"](run_dir / "classification_annotations.json", annotation)
    print("本次结果目录：", run_dir)
    print(json.dumps(results, ensure_ascii=False, indent=2))

    # 重新打开笔记本后评分时，可把 run_dir 设置为推理单元格打印的路径。
    run_dir = Path(run_dir)
    prediction_path = run_dir / "native_predictions.json"
    annotation_path = run_dir / "classification_annotations.json"
    predictions = contract["read"](prediction_path)
    annotation = contract["read"](annotation_path)
    native_results = contract["read"](run_dir / "results.json")
    if native_results["samples"] != (limit or 5000) or len(predictions) != (limit or 5000):
        raise ValueError("评分需要完整的 5,000 张 COCO val2017 预测")

    metadata = {
        "model": {"model_id": native_results["model"]},
        "dataset": native_results["dataset"],
        "qualification": "COCO val2017 real-image-only independent evaluation",
        "limitations": [
            "All images are labeled by human by dataset selection. Accuracy measures human-class recall only.",
            "The overlap with Sumsub training data is unknown.",
        ],
        "selection": {"expected_images": 5000, "scored_images": len(predictions)},
        "source": {
            "predictions": {"path": str(prediction_path), "sha256": contract["file_hash"](prediction_path)},
            "ground_truth": {
                "kind": "fixed_label_from_dataset_selection",
                "path": str(annotation_path),
                "sha256": contract["file_hash"](annotation_path),
                "dataset_archive": str(ZIP_PATH),
                "label": "by human",
            },
        },
    }
    bundle_dir = run_dir / "score_classification"
    if bundle_dir.exists():
        saved_annotation, saved_predictions, saved_protocol = contract["load_bundle"](bundle_dir)
        if (saved_annotation != annotation or saved_predictions != predictions
                or saved_protocol.get("source") != metadata["source"]):
            raise ValueError(f"已有评分包与本次原始输出不一致：{bundle_dir}")
    else:
        contract["publish"](bundle_dir, annotation, predictions, dict(metadata, phase=ctx.phase))
