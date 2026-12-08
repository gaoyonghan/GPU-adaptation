from types import SimpleNamespace
from collections import Counter
import re
import time


MODEL_ID = "dima806/face_emotions_image_detection"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def dataset_manifest(data_dir, id_to_label, limit):
    label_to_id = {label.strip().casefold(): index for index, label in id_to_label.items()}
    if len(label_to_id) != len(id_to_label):
        raise ValueError(f"模型类别名称存在歧义：{id_to_label}")
    samples = []
    for path in sorted(data_dir.rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
            continue
        relative = path.relative_to(data_dir)
        if any(part.startswith(".") or part == "__MACOSX" for part in relative.parts):
            continue
        source_label = path.parent.name
        label_key = re.sub(r"^\d+\.\s*", "", source_label).strip().casefold()
        if label_key not in label_to_id:
            raise ValueError(f"图片父目录无法匹配模型标签：{relative}。请指定正确的 --data-dir。")
        samples.append({"sample_id": relative.as_posix(), "label": label_to_id[label_key],
                        "source_label": source_label})
    if not samples:
        raise ValueError(f"{data_dir} 中没有已解压的图片。请先解压数据集并检查路径。")
    return samples[:limit] if limit is not None else samples


def infer(args, model, processor, samples):
    import torch
    import torch_npu
    from PIL import Image
    from torchvision.transforms import Compose, Normalize, Resize, ToTensor
    from tqdm.auto import tqdm

    device = torch.device(args.device)
    model.to(device).eval()
    size = processor.size["height"]
    transform = Compose([Resize((size, size)), ToTensor(),
                         Normalize(mean=processor.image_mean, std=processor.image_std)])
    predictions = []
    forward_seconds = 0.0
    torch.npu.synchronize(device)
    start = time.perf_counter()
    with torch.inference_mode(), tqdm(total=len(samples), desc="表情分类评测") as progress:
        for offset in range(0, len(samples), args.batch_size):
            batch = samples[offset:offset + args.batch_size]
            images = []
            for sample in batch:
                path = args.data_dir / sample["sample_id"]
                with Image.open(path) as image:
                    images.append(transform(image.convert("RGB")))
            pixels = torch.stack(images).to(device)
            torch.npu.synchronize(device)
            forward_start = time.perf_counter()
            logits = model(pixel_values=pixels).logits
            torch.npu.synchronize(device)
            forward_seconds += time.perf_counter() - forward_start
            logits = logits.float().cpu()
            # 同分时优先较小的输出 ID，与原笔记本的 argmax 一致。
            ranking = logits.argsort(dim=1, descending=True, stable=True)
            ranked_scores = logits.gather(1, ranking).tolist()
            for sample, ids, scores in zip(batch, ranking.tolist(), ranked_scores, strict=True):
                predictions.append({"sample_id": sample["sample_id"], "prediction": ids[0],
                                    "topk": ids, "scores": scores})
            progress.update(len(batch))
    torch.npu.synchronize(device)
    return predictions, time.perf_counter() - start, forward_seconds


def run(ctx):
    MODEL_ID = ctx.model_id
    MODEL_DIR = ctx.weights
    DATA_DIR = ctx.data
    run_dir = ctx.run
    contract = ctx.contract
    limit = 10 if ctx.phase == "smoke" else None
    args = SimpleNamespace(model_dir=MODEL_DIR, data_dir=DATA_DIR, batch_size=32, limit=limit, device=ctx.device)
    model_config = contract["read"](args.model_dir / "config.json")
    id_to_label = {int(index): str(label) for index, label in model_config["id2label"].items()}
    if sorted(id_to_label) != list(range(len(id_to_label))) or not id_to_label:
        raise ValueError(f"模型配置中的输出类别 ID 不连续：{id_to_label}")
    samples = dataset_manifest(args.data_dir, id_to_label, args.limit)
    counts = Counter(id_to_label[sample["label"]] for sample in samples)
    print("本次评测样本：", len(samples), dict(counts), flush=True)

    from transformers import ViTForImageClassification, ViTImageProcessor

    processor = ViTImageProcessor.from_pretrained(args.model_dir, local_files_only=True)
    model = ViTForImageClassification.from_pretrained(
        args.model_dir, local_files_only=True, use_safetensors=True,
    )
    if model.config.num_labels != len(id_to_label):
        raise ValueError("模型输出维度与 id2label 的类别数量不一致")
    predictions, elapsed, forward_seconds = infer(args, model, processor, samples)

    annotation = {
        "schema": "model-eval/classification-annotations/v1",
        "categories": [{"id": index, "name": label} for index, label in sorted(id_to_label.items())],
        "samples": samples,
    }
    prediction_path = run_dir / "native_predictions.json"
    annotation_path = run_dir / "classification_annotations.json"
    contract["write"](prediction_path, predictions)
    contract["write"](annotation_path, annotation)
    contract["write"](run_dir / "results.json", {
        "model": MODEL_ID, "samples": len(samples), "batch_size": args.batch_size,
        "device": ctx.device, "total_seconds": elapsed, "inference_seconds": forward_seconds,
        "measurement": "image read, author validation transforms, transfer, inference and prediction capture",
    })
    bundle = run_dir / "score_classification"
    contract["publish"](bundle, annotation, predictions, {"phase": ctx.phase,
        "model": {"model_id": MODEL_ID, "path": str(args.model_dir.resolve())},
        "dataset": {"name": "Local face emotion images (OAHEGA candidate)",
                    "path": str(args.data_dir.resolve()),
                    "split": "first_n_local_images" if args.limit is not None else "all_local_images"},
        "qualification": "independent_local_evaluation",
        "limitations": [
            "Labels come from local image parent directories mapped to the checkpoint's id2label.",
            "The original resampled Kaggle split and overlap with model training data are unverified.",
        ],
        "selection": {"scored_images": len(samples), "limit": args.limit},
        "conversion": {"score_type": "logit", "ranking": "descending_logit_stable_class_order"},
        "source": {
            "predictions": {"path": str(prediction_path), "sha256": contract["file_hash"](prediction_path)},
            "ground_truth": {"path": str(annotation_path), "sha256": contract["file_hash"](annotation_path)},
        },
    })

    # The source face notebook exports a confusion matrix and classification report.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, classification_report
    output_dir = run_dir / "visualization"
    output_dir.mkdir()
    truth = [row["label"] for row in samples]
    guesses = [row["prediction"] for row in predictions]
    ordered_ids = sorted(id_to_label)
    names = [id_to_label[i] for i in ordered_ids]
    matrix = confusion_matrix(truth, guesses, labels=ordered_ids)
    fig, ax = plt.subplots(figsize=(8, 6))
    display = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(display, ax=ax)
    ax.set(xticks=range(len(names)), yticks=range(len(names)),
           xticklabels=names, yticklabels=names,
           xlabel="Predicted label", ylabel="True label")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max()/2 else "black")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)
    (output_dir / "classification_report.txt").write_text(
        classification_report(truth, guesses, labels=ordered_ids,
                              target_names=names, digits=4, zero_division=0), encoding="utf-8")
