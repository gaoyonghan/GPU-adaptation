#!/usr/bin/env python3
"""Evaluate the local NSFW SigLIP classifier on labeled Parquet shards."""
import argparse
import sys
sys.dont_write_bytecode = True
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

from PIL import Image
import pyarrow.parquet as pq
import torch
import torch_npu
from device_runtime import select_device, synchronize, device_name, execution_info
from transformers import AutoImageProcessor, AutoModelForImageClassification

TASK_DIR = next(parent for parent in Path(__file__).resolve().parents if (parent / "evaluate.py").is_file())
sys.path.insert(0,str(TASK_DIR))
from output_format import file_hash, publish, read, require, write


SOURCE_NAMES = ["anime drawing", "hentai", "neutral", "porn", "sexy"]
MODEL_NAMES = ["Anime Picture", "Hentai", "Normal", "Pornography", "Enticing or Sensual"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model-dir",type=Path,default=Path(__file__).resolve().parents[1]/"weights")
    parser.add_argument("--device",default="npu:0")
    args = parser.parse_args()
    require(args.batch_size > 0 and args.limit >= 0, "Invalid batch size or limit")
    require(not args.output.exists(), "Choose a new output directory")
    device = select_device(args.device)
    model_dir = args.model_dir
    labels = {int(i): name for i, name in read(model_dir / "config.json")["id2label"].items()}
    require(labels == dict(enumerate(MODEL_NAMES)), "Unexpected model class order")
    paths = sorted(args.dataset.glob("*.parquet"))
    require(len(paths) == 5, "Expected five Parquet shards")

    samples = []
    sources = {}
    total_rows = 0
    for path in paths:
        parquet = pq.ParquetFile(path)
        info = json.loads(parquet.schema_arrow.metadata[b"huggingface"])
        require(info["info"]["features"]["label"]["names"] == SOURCE_NAMES,
                "Unexpected Parquet label order")
        targets = parquet.read(columns=["label"]).column("label").to_pylist()
        for index, target in enumerate(targets):
            require(type(target) is int and target in labels, "Invalid source target")
            samples.append(dict(sample_id=f"{path.name}:row:{index}", label=target))
        sources[path.name] = dict(sha256=file_hash(path), rows=len(targets))
        total_rows += len(targets)
    require(total_rows == 26483 and len({s["sample_id"] for s in samples}) == total_rows,
            "Unexpected dataset size or duplicate identity")
    if args.limit:
        require(args.limit <= total_rows, "Limit exceeds dataset")
        samples = samples[:args.limit]

    processor = AutoImageProcessor.from_pretrained(model_dir, local_files_only=True, use_fast=False)
    model, loading = AutoModelForImageClassification.from_pretrained(
        model_dir, local_files_only=True, output_loading_info=True)
    require(not any(loading.get(key) for key in
                    ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs")),
            f"Checkpoint loading mismatch: {loading}")
    model = model.eval().to(device)
    predictions = []
    forward_seconds = 0.0
    with torch.inference_mode():
        for path in paths:
            row_index = 0
            for record_batch in pq.ParquetFile(path).iter_batches(
                    batch_size=args.batch_size, columns=["image", "label"]):
                remaining = len(samples) - len(predictions)
                if remaining == 0:
                    break
                rows = record_batch.to_pylist()[:remaining]
                images = []
                for row in rows:
                    require(row["image"]["bytes"] is not None, "Missing embedded image")
                    with Image.open(BytesIO(row["image"]["bytes"])) as image:
                        images.append(image.convert("RGB"))
                inputs = processor(images, return_tensors="pt").to(device)
                require(tuple(inputs["pixel_values"].shape[-2:])==(256,256), "Expected 256x256 input")
                synchronize(device)
                start = perf_counter()
                logits = model(**inputs).logits
                synchronize(device)
                forward_seconds += perf_counter() - start
                require(logits.device.type == device.type and logits.shape == (len(rows), 5),
                        "Invalid output shape or device")
                values, indices = logits.topk(1, dim=1)
                for offset, (ranking, scores) in enumerate(zip(indices.cpu().tolist(), values.cpu().tolist())):
                    sid = f"{path.name}:row:{row_index + offset}"
                    expected = samples[len(predictions)]
                    require(sid == expected["sample_id"] and rows[offset]["label"] == expected["label"],
                            "Prediction identity or target mismatch")
                    predictions.append(dict(sample_id=sid, prediction=ranking[0], topk=ranking, scores=scores))
                row_index += len(rows)
                if len(predictions) == len(rows) or len(predictions) == len(samples) or len(predictions) % 3200 == 0:
                    print(f"{device.type.upper()} inference {len(predictions)}/{len(samples)}", flush=True)
    require(len(predictions) == len(samples), "Incomplete inference")
    for path in paths:
        require(file_hash(path) == sources[path.name]["sha256"], "Source changed during inference")

    annotation = dict(schema="model-eval/classification-annotations/v1",
                      categories=[dict(id=i, name=name) for i, name in sorted(labels.items())],
                      samples=samples)
    metadata = dict(
        model=dict(model_id="strangerguardhf/nsfw-image-detection"),
        dataset=dict(id="strangerguardhf/NSFW-MultiDomain-Classification",
                     split="uploaded_shards_no_explicit_split"),
        qualification="smoke_subset" if args.limit else "uploaded_dataset_full",
        limitations=["Files contain no train/test split marker; independence from model training is unverified."],
        selection=dict(phase="smoke" if args.limit else "full", expected_images=len(samples),
                       selected_images=len(samples), source_images=total_rows),
        conversion=dict(label_mapping=[dict(source=i, source_name=name, destination=i,
                                             destination_name=labels[i]) for i, name in enumerate(SOURCE_NAMES)],
                        ranking="native_top1", score_type="logits"),
        preprocessing=dict(actual_input_size=[3,256,256],source="local preprocessor_config.json, use_fast=False"),
        source=dict(inference_code={"entrypoint":file_hash(Path(__file__).resolve().parents[1]/"inference.py"),
                                    "worker":file_hash(Path(__file__).resolve())},
                    ground_truth=dict(kind="parquet_label_column", files=sources),
                    model_files={name: file_hash(model_dir / name) for name in
                                 ("model.safetensors", "config.json", "preprocessor_config.json")}),
        native_execution=[dict(device=str(device),device_name=device_name(device),dtype=str(next(model.parameters()).dtype),torch=torch.__version__,**execution_info(device))])
    publish(args.output, annotation, predictions, metadata)
    timed_images = len(predictions)
    timing = dict(scope="model forward with device synchronization", timed_images=timed_images,
                  forward_seconds=forward_seconds,
                  mean_forward_ms_per_image=forward_seconds / timed_images * 1000,
                  device=device_name(device), dtype=str(next(model.parameters()).dtype),
                  batch_size=args.batch_size)
    write(args.output / "forward_timing.json", timing)
    correct = sum(s["label"] == p["prediction"] for s, p in zip(samples, predictions))
    print(dict(native_top1_correct=correct,
               images=timed_images, class_counts=dict(Counter(s["label"] for s in samples))), flush=True)
    print(timing, flush=True)


if __name__ == "__main__":
    main()

