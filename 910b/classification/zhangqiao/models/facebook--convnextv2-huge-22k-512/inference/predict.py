#!/usr/bin/env python3
"""Run the local Hugging Face ConvNeXt V2 Huge on Ascend NPU and publish a unified bundle."""
import argparse
import csv
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from time import perf_counter

import torch
import torch_npu
from device_runtime import select_device, synchronize, device_name, execution_info
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

TASK_DIR = next(parent for parent in Path(__file__).resolve().parents if (parent / "evaluate.py").is_file())
sys.path.insert(0, str(TASK_DIR))
from output_format import file_hash, publish, read, require, write


def validation_samples(dataset, labels):
    meta = dataset / "meta"
    mapping = read(meta / "class_to_idx.json")
    synsets = [line.split(maxsplit=1) for line in
               (meta / "LOC_synset_mapping.txt").read_text(encoding="utf-8").splitlines()]
    require(len(mapping) == len(synsets) == len(labels) == 1000,
            "ImageNet category count mismatch")
    require(all(mapping.get(synset) == idx and labels.get(idx) == name
                for idx, (synset, name) in enumerate(synsets)),
            "ImageNet categories do not match model output order")

    manifest = dataset.parent / "imagenet-1k" / "hf_labels.csv"
    preparation = read(manifest.parent / "preparation_report.json")
    require(file_hash(manifest) == preparation["label_manifest_sha256"],
            "ImageNet label manifest hash mismatch")
    samples = []
    sample_ids = set()
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["file_name"].strip()
            wnid = row["wnid"].strip()
            target = int(row["class_id"])
            filename = Path(name)
            suffix = "_" + wnid
            require(wnid in mapping and mapping[wnid] == target,
                    f"ImageNet manifest class mismatch: {name}")
            require(filename.stem.endswith(suffix),
                    f"Invalid ImageNet filename: {name}")
            image_name = filename.stem[:-len(suffix)] + filename.suffix
            relative = Path(wnid) / image_name
            require((dataset / "val" / relative).is_file(),
                    f"Missing ImageNet validation image: {relative}")
            require(name not in sample_ids, f"Duplicate ImageNet sample: {name}")
            sample_ids.add(name)
            samples.append((relative.as_posix(), target))
    counts = {target: sum(label == target for _, label in samples)
              for target in range(1000)}
    require(len(samples) == 50000 and len(sample_ids) == 50000
            and set(counts.values()) == {50},
            "ImageNet label manifest must cover 50000 images, 50 per class")
    return samples



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parents[1] / "weights")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="Smoke sample count; 0 evaluates all images")
    parser.add_argument("--evaluate", action="store_true", help="Call the task shared scorer after inference")
    parser.add_argument("--device", default="npu:0", help="npu:N")
    args = parser.parse_args()
    require(args.batch_size > 0 and 0 <= args.limit < 50000, "Invalid batch size or smoke limit")
    require(not args.output.exists(), "Output already exists; choose a fresh directory")
    device = select_device(args.device)
    config = read(args.model_dir / "config.json")
    labels = {int(idx): name for idx, name in config["id2label"].items()}
    samples = validation_samples(args.dataset, labels)
    phase = "smoke" if args.limit else "full"
    if args.limit:
        samples = [samples[i * len(samples) // args.limit] for i in range(args.limit)]

    processor = AutoImageProcessor.from_pretrained(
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
                with Image.open(args.dataset / "val" / name) as image:
                    images.append(image.convert("RGB"))
            inputs = processor(images, return_tensors="pt").to(device)
            require(tuple(inputs["pixel_values"].shape[-2:]) == (512, 512), "Expected actual 512x512 pixel input")
            synchronize(device)
            start_forward = perf_counter()
            logits = model(**inputs).logits
            synchronize(device)
            forward_seconds += perf_counter() - start_forward
            timed_images += len(batch)
            require(logits.device.type == device.type and logits.shape == (len(batch), len(labels)),
                    "Unexpected logits device or shape")
            scores, topk = logits.topk(5, dim=1)
            for (name, _), ranking, values in zip(batch, topk.cpu().tolist(), scores.cpu().tolist()):
                predictions.append(dict(sample_id=name, prediction=ranking[0], topk=ranking, scores=values))
            if start == 0 or len(predictions) == len(samples) or start // args.batch_size % 100 == 0:
                print(f"{device.type.upper()} inference {len(predictions)}/{len(samples)}", flush=True)

    metadata = dict(
        model=dict(model_id="facebook/convnextv2-huge-22k-512"),
        dataset=dict(id="imagenet-1k", split="validation"),
        qualification="smoke_subset" if args.limit else "official_validation",
        limitations=["Smoke subset used to validate integration"] if args.limit else [],
        selection=dict(phase=phase, selected_images=len(samples), expected_images=len(samples)),
        conversion=dict(ranking="native_saved_order", score_type="logits"),
        native_execution=[dict(device=str(device), device_name=device_name(device), torch=torch.__version__, dtype=str(next(model.parameters()).dtype), **execution_info(device))],
        preprocessing=dict(actual_input_size=[3,512,512], image_processor=type(processor).__name__,
                           source="local preprocessor_config.json, use_fast=False"),
        source=dict(inference_code={"entrypoint":file_hash(Path(__file__).resolve().parents[1]/"inference.py"),
                                    "worker":file_hash(Path(__file__).resolve())},
                    ground_truth={
            "hf_labels.csv": file_hash(args.dataset.parent / "imagenet-1k" / "hf_labels.csv"),
            "class_to_idx.json": file_hash(args.dataset / "meta" / "class_to_idx.json"),
            "LOC_synset_mapping.txt": file_hash(args.dataset / "meta" / "LOC_synset_mapping.txt"),
        },
                    model_files={name: file_hash(args.model_dir / name) for name in
                                 ("config.json", "preprocessor_config.json", "model.safetensors")}))
    publish(args.output, annotation, predictions, metadata)
    timing = dict(definition="synchronized model forward total / actual timed images * 1000; excludes preprocessing, copies and scoring; includes first forward; no excluded warmup", phase=phase, device=device_name(device),
                  dtype=str(next(model.parameters()).dtype), batch_size=args.batch_size,
                  forward_seconds=forward_seconds, timed_images=timed_images,
                  mean_forward_ms_per_image=forward_seconds / timed_images * 1000)
    write(args.output / "forward_timing.json", timing)
    print(timing, flush=True)
    if args.evaluate:
        from evaluate import evaluate
        print(evaluate(args.output)["metrics"], flush=True)


if __name__ == "__main__":
    main()

