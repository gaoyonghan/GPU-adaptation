#!/usr/bin/env python3
"""Run the approved shared ImageNet classification diagnostic on A100."""
from pathlib import Path
TASK_ROOT = Path(__file__).resolve().parents[5]

import fcntl
import json
import os
import runpy
import sys
import time
import traceback
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = (Path(__file__).resolve().parents[4])
SETUP = ROOT / "environment_setup"
MODELS = TASK_ROOT / 'zhoujianjie/models'
SPECS = {
    "flaviagiammarino/pubmed-clip-vit-base-patch32": (
        "26c0c67f6da303ad2a38909130bd35744ea93517",
        "PubMedCLIP RGB resize 285, crop 250, ImageNet normalization",
    ),
    "OysterQAQ/DanbooruCLIP": (
        "aa2e603035bdf3e414e349f98ab2f9d3f6b43c5d",
        "Checkpoint CLIPImageProcessor RGB bicubic resize and crop 224",
    ),
}


def scoped(path):
    if not (path.resolve().is_relative_to(ROOT) or path.resolve().is_relative_to(TASK_ROOT)):
        raise ValueError(f"path outside A100 user directory: {path}")
    return path


def write_json(path, payload):
    scoped(path.parent).mkdir(parents=True, exist_ok=True)
    temp = scoped(path.with_suffix(".json.part"))
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temp.replace(scoped(path))


def bootstrap():
    tmp = scoped(SETUP / "tmp")
    tmp.mkdir(exist_ok=True)
    cache = str(scoped(SETUP / "cache"))
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TMPDIR=str(tmp),
        HF_HOME=cache, XDG_CACHE_HOME=cache, TORCH_HOME=cache,
        PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python",
    )
    previous = sys.argv
    sys.argv = ["run_model.py", "--check-imports"]
    try:
        runpy.run_path(str(scoped(SETUP / "run_model.py")), run_name="__main__")
    except SystemExit as error:
        if error.code:
            raise
    finally:
        sys.argv = previous
    sources = scoped(SETUP / "native_sources/evaluation_audit")
    sys.path[:0] = [str(sources), str(sources.parent), str(scoped(SETUP))]


def checkpoint(model_id, revision, preprocessing):
    directory = scoped(MODELS / model_id.replace("/", "__") / "weights")
    for entry in directory.iterdir():
        scoped(entry)
    receipt = json.loads((directory / "download_receipt.json").read_text())
    filename = "pytorch_model.bin"
    if (receipt["model_id"], receipt["revision"]) != (model_id, revision) or filename not in receipt["files"]:
        raise ValueError(f"model receipt mismatch: {model_id}")
    weights = directory / filename
    return {
        "model_id": model_id,
        "checkpoint_revision": revision,
        "checkpoint_path": str(weights),
        "image_preprocessing": preprocessing,
        "official_reference_top1_percent": None,
    }


def preflight(imagenet, selected=SPECS):
    import pyarrow.parquet as pq

    print("PREFLIGHT checking 14 validation shards and selected checkpoints", flush=True)
    for shard in imagenet.dataset_shards():
        scoped(shard)
        scoped(SETUP / "imagenet_frozen_metadata" / f"{shard.name}.metadata")
    dataset = imagenet.verify_dataset()
    distribution = Counter()
    for shard in imagenet.dataset_shards():
        for batch in pq.ParquetFile(shard).iter_batches(columns=["label"]):
            distribution.update(batch.column(0).to_pylist())
    if distribution != dict.fromkeys(range(1000), 50):
        raise ValueError("ImageNet label histogram differs from 50 images for each of 1000 labels")
    scoped(imagenet.CLASS_NAMES_FILE)
    scoped(imagenet.PROMPTS_FILE)
    labels, templates = imagenet.protocol_text("clip_80")
    protocol = {
        "name": "clip_80",
        "class_count": len(labels),
        "templates": templates,
        "classifier": "Normalize each text feature, average per class, then normalize each class vector",
        "metric": "100 * count(highest cosine similarity class index equals validation label) / image count",
        "classification_scope": "user_approved_engineering_diagnostic",
    }
    models = [checkpoint(model_id, *SPECS[model_id]) for model_id in selected]
    for model in models:
        print("PREFLIGHT_MATCH", json.dumps({
            **model, "dataset": dataset["repo_id"], "split": dataset["split"],
            "dataset_revision": dataset["revision"], "test_images": dataset["rows"],
            "protocol": protocol["name"], "metric": protocol["metric"],
            "classification_scope": protocol["classification_scope"],
        }), flush=True)
    return dataset, protocol, models, labels, templates


def run_model(imagenet, dataset, protocol, record, labels, templates, *,
              batch_size=64, forward_timer=None):
    import torch
    from evaluate_b01 import TransformersAdapter, tensor_from_feature
    from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor

    model_id = record["model_id"]
    is_pubmed = model_id.startswith("flaviagiammarino/")
    directory = Path(record["checkpoint_path"]).parent
    import evaluate_b01

    original_model_dir = evaluate_b01.model_dir
    evaluate_b01.model_dir = lambda requested: directory if requested == model_id else original_model_dir(requested)
    try:
        adapter = TransformersAdapter(model_id)
    finally:
        evaluate_b01.model_dir = original_model_dir

    if forward_timer is not None:
        forward_timer.attach(adapter.model, "get_image_features")

    if is_pubmed:
        transform = Compose([
            Resize(285), CenterCrop((250, 250)), ToTensor(),
            Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        encode_text = adapter.text_features

        def pubmed_text(prompts):
            return encode_text([unicodedata.normalize("NFKD", value)[:77] for value in prompts])

        def pubmed_images(images):
            pixels = torch.stack([transform(image) for image in images]).cuda()
            features = tensor_from_feature(adapter.model.get_image_features(
                pixel_values=pixels, interpolate_pos_encoding=True,
            ))
            return torch.nn.functional.normalize(features.float(), dim=-1)

        adapter.text_features = pubmed_text
        adapter.image_features = pubmed_images

    output = scoped(Path(os.environ["ZERO_SHOT_OUTPUT_ROOT"]) / "metrics.json")
    started = time.perf_counter()
    print(f"ENCODING_PROMPTS {model_id} prompts={len(labels) * len(templates)}", flush=True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        classifier, _ = imagenet.build_classifier(adapter, labels, templates, 256)
    seen = correct = next_report = 0
    shard_stats = {}
    for shard, images, labels_batch in imagenet.parquet_batches(batch_size):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            features = adapter.image_features(images)
        ranking = (features @ classifier.T).argmax(dim=1).cpu()
        count = len(labels_batch)
        hits = int((ranking == torch.tensor(labels_batch)).sum())
        correct += hits
        seen += count
        stats = shard_stats.setdefault(shard, {"images": 0, "correct_top1": 0})
        stats["images"] += count
        stats["correct_top1"] += hits
        if seen >= next_report:
            print(f"PROGRESS {model_id} {seen}/{dataset['rows']}", flush=True)
            next_report = (seen // 5000 + 1) * 5000
    if seen != dataset["rows"] or len(shard_stats) != dataset["parquet_shards"]:
        raise ValueError(f"evaluation coverage mismatch: {model_id} {seen} {len(shard_stats)}")
    result = {
        **record, "purpose": protocol["classification_scope"], "status": "completed",
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset, "protocol": protocol,
        "text_preprocessing": "NFKD[:77], then checkpoint tokenizer" if is_pubmed else "Checkpoint tokenizer",
        "sample_count": seen, "correct_top1": correct,
        "top1_percent": 100 * correct / seen,
        "classification_top1_percent": 100 * correct / seen,
        "shards": shard_stats, "elapsed_seconds": round(time.perf_counter() - started, 2),
        "accelerator": torch.cuda.get_device_name(),
        "pytorch_version": torch.__version__,
    }
    if forward_timer is not None:
        return result
    write_json(output, result)
    print("RESULT", json.dumps({
        "model_id": model_id, "path": str(output), "sample_count": seen, "correct_top1": correct, "top1_percent": result["top1_percent"],
    }), flush=True)


def main():
    if Path.cwd().resolve() != ROOT:
        raise RuntimeError("A100 working directory mismatch")
    with scoped(SETUP / "tmp").joinpath("two_imagenet_top1.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bootstrap()
        import imagenet_native_a100 as imagenet
        import torch

        dataset, protocol, records, labels, templates = preflight(imagenet)
        if not torch.cuda.is_available():
            raise RuntimeError("A100 CUDA device unavailable")
        torch.set_num_threads(4)
        failed = False
        for record in records:
            try:
                run_model(imagenet, dataset, protocol, record, labels, templates)
            except Exception:
                traceback.print_exc()
                failed = True
            torch.cuda.empty_cache()
        return int(failed)


if __name__ == "__main__":
    sys.exit(main())
