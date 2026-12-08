#!/usr/bin/env python3
"""Run the local Hugging Face brain MRI Swin-Tiny on Ascend NPU and publish a unified bundle."""
import argparse
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from time import perf_counter

import torch
import torch_npu
from device_runtime import select_device, synchronize, device_name, execution_info
from PIL import Image
from transformers import ViTImageProcessor, AutoModelForImageClassification

TASK_DIR = next(parent for parent in Path(__file__).resolve().parents if (parent / "evaluate.py").is_file())
sys.path.insert(0, str(TASK_DIR))
from output_format import file_hash, publish, read, require, write


def test_samples(dataset, labels):
    require(labels == {0:"glioma_tumor",1:"meningioma_tumor",2:"no_tumor",3:"pituitary_tumor"},
            "Unexpected brain tumor model label mapping")
    counts = {"glioma_tumor":100,"meningioma_tumor":115,"no_tumor":105,"pituitary_tumor":74}
    require({p.name for p in (dataset / "Testing").iterdir() if p.is_dir()} == set(counts),
            "Unexpected Testing class directories")
    samples = []
    for target, name in sorted(labels.items()):
        images = sorted(path for path in (dataset / "Testing" / name).iterdir()
                        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"})
        require(len(images) == counts[name], f"Unexpected test sample count for {name}: {len(images)}")
        samples.extend((path.relative_to(dataset / "Testing").as_posix(), target) for path in images)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parents[1] / "weights")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    require(args.batch_size > 0, "Invalid batch size")
    require(not args.output.exists(), "Output already exists; choose a fresh directory")
    device = select_device(args.device)
    config = read(args.model_dir / "config.json")
    labels = {int(idx): name for idx, name in config["id2label"].items()}
    samples = test_samples(args.dataset, labels)
    require(0 <= args.limit < len(samples), "Use --max-images 0 for all 394 images, or a positive limit below 394")
    phase = "smoke" if args.limit else "full"
    if args.limit:
        samples = [samples[i * len(samples) // args.limit] for i in range(args.limit)]

    dataset_manifest = dict(split="Testing", label_mapping=labels,
        samples=[dict(sample_id=name,label=target,size=(args.dataset/"Testing"/name).stat().st_size,
                      mtime_ns=(args.dataset/"Testing"/name).stat().st_mtime_ns) for name,target in samples])

    processor = ViTImageProcessor.from_pretrained(
        args.model_dir, local_files_only=True, use_fast=False)
    model, loading_info = AutoModelForImageClassification.from_pretrained(
        args.model_dir, local_files_only=True, output_loading_info=True)
    require(not any(loading_info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")),
            f"Checkpoint load incomplete: {loading_info}")
    model = model.eval().to(device)

    annotation = dict(schema="model-eval/classification-annotations/v1",
                      categories=[dict(id=idx, name=labels[idx]) for idx in sorted(labels)],
                      samples=[dict(sample_id=name, label=target) for name, target in samples])
    predictions = []
    forward_seconds = 0.0
    timed_images = 0
    with torch.inference_mode():
        for start in range(0, len(samples), args.batch_size):
            batch = samples[start:start + args.batch_size]
            images = []
            for name, _ in batch:
                with Image.open(args.dataset / "Testing" / name) as image:
                    images.append(image.convert("RGB"))
            inputs = processor(images, return_tensors="pt").to(device)
            require(tuple(inputs["pixel_values"].shape[-2:]) == (224,224), "Expected 224x224 input")
            synchronize(device)
            start_forward = perf_counter()
            logits = model(**inputs).logits
            synchronize(device)
            forward_seconds += perf_counter() - start_forward
            timed_images += len(batch)
            require(logits.device.type == device.type and logits.shape == (len(batch), len(labels)),
                    "Unexpected logits device or shape")
            scores, topk = logits.topk(1, dim=1)
            for (name, _), ranking, values in zip(batch, topk.cpu().tolist(), scores.cpu().tolist()):
                predictions.append(dict(sample_id=name, prediction=ranking[0], topk=ranking, scores=values))
            if start == 0 or len(predictions) == len(samples) or start // args.batch_size % 100 == 0:
                print(f"{device.type.upper()} inference {len(predictions)}/{len(samples)}", flush=True)

    metadata = dict(
        model=dict(model_id="Devarshi/Brain_Tumor_Classification"),
        dataset=dict(id="Brain-Tumor-Classification", split="Testing"),
        qualification="smoke_subset" if args.limit else "dataset_test_split",
        limitations=["Original author training/evaluation split is undisclosed; independence from this Testing split is unverified."] + (["Smoke subset used to validate integration"] if args.limit else []),
        selection=dict(phase=phase, selected_images=len(samples), expected_images=len(samples)),
        conversion=dict(ranking="native_saved_order", score_type="logits"),
        native_execution=[dict(device=str(device),device_name=device_name(device),torch=torch.__version__,dtype=str(next(model.parameters()).dtype),**execution_info(device))],
        preprocessing=dict(actual_input_size=[3,224,224], source="local preprocessor_config.json; explicit ViTImageProcessor for legacy ViTFeatureExtractor", processor=processor.to_dict()),
        source=dict(inference_code={"entrypoint":file_hash(Path(__file__).resolve().parents[1]/"inference.py"),
                                    "worker":file_hash(Path(__file__).resolve())},
                    ground_truth=dict(kind="class_directory", path=str(args.dataset / "Testing")),
                    model_files={name: file_hash(args.model_dir / name) for name in
                                 ("config.json", "preprocessor_config.json", "model.safetensors")}))
    require(timed_images == len(predictions) == len(samples), "Incomplete inference coverage")
    for row in dataset_manifest["samples"]:
        stat=(args.dataset/"Testing"/row["sample_id"]).stat()
        require(stat.st_size==row["size"] and stat.st_mtime_ns==row["mtime_ns"], "Dataset changed during inference")
    publish(args.output, annotation, predictions, metadata)
    write(args.output/"dataset_manifest.json",dataset_manifest)
    timing = dict(definition="synchronized model forward total / actual timed images * 1000; excludes preprocessing, copies and scoring; includes first forward; no excluded warmup", phase=phase, device=device_name(device),
                  dtype=str(next(model.parameters()).dtype), batch_size=args.batch_size,
                  forward_seconds=forward_seconds, timed_images=timed_images,
                  mean_forward_ms_per_image=forward_seconds / timed_images * 1000)
    write(args.output / "forward_timing.json", timing)
    print(timing, flush=True)


if __name__ == "__main__":
    main()

