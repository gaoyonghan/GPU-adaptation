#!/usr/bin/env python3
"""Run the local military aircraft ViT on Ascend NPU and publish a company-compatible bundle."""
import argparse
from pathlib import Path
from time import perf_counter

import torch
import torch_npu
from device_runtime import select_device, synchronize, device_name, execution_info
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(next(parent for parent in Path(__file__).resolve().parents if (parent / "evaluate.py").is_file())))
from output_format import file_hash, publish, read, require, write


def validation_samples(dataset, labels):
    require(set(labels)==set(range(46)) and len(set(labels.values()))==46, "Expected 46 unique model labels")
    spec=read(Path(__file__).with_name("dataset_spec.json"))
    directories={p.name for p in dataset.iterdir() if p.is_dir()}
    require(directories==set(spec["class_counts"]), "Dataset class directories differ from registered upload")
    require(directories<=set(labels.values()), "Dataset class missing from model mapping")
    samples=[]
    for target,name in sorted(labels.items()):
        if name not in directories:
            continue
        paths=sorted((dataset/name).iterdir())
        require(len(paths)==spec["class_counts"][name], "Unexpected image count for "+name)
        require(all(p.is_file() and p.suffix.lower() in {".jpg",".jpeg",".png",".webp",".bmp",".tif",".tiff"} for p in paths),"Unexpected class directory content")
        samples.extend((p.relative_to(dataset).as_posix(),target) for p in paths)
    require(len(samples)==len({name for name,_ in samples})==spec["expected_images"],"Unexpected sample count or duplicate identity")
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parents[1] / "weights")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="Smoke sample count; 0 evaluates all images")
    args = parser.parse_args()
    require(args.batch_size > 0 and 0 <= args.limit < 4300, "Invalid batch size or smoke limit")
    require(not args.output.exists(), "Output already exists; choose a fresh directory")
    device = select_device(args.device)
    config = read(args.model_dir / "config.json")
    labels = {int(idx): name for idx, name in config["id2label"].items()}
    samples = validation_samples(args.dataset, labels)
    phase = "smoke" if args.limit else "full"
    if args.limit:
        samples = [samples[i * len(samples) // args.limit] for i in range(args.limit)]


    dataset_manifest = dict(dataset_root=str(args.dataset),
               label_mapping=labels,
               samples=[dict(sample_id=name, label=target,
                             size=(args.dataset / name).stat().st_size,
                             mtime_ns=(args.dataset / name).stat().st_mtime_ns)
                        for name, target in samples])
    import hashlib, json
    manifest_hash = hashlib.sha256((json.dumps(dataset_manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()).hexdigest()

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
                with Image.open(args.dataset / name) as image:
                    images.append(image.convert("RGB"))
            inputs = processor(images, return_tensors="pt").to(device)
            require(tuple(inputs["pixel_values"].shape[-2:])==(224,224),"Expected 224x224 input")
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
        model=dict(model_id="Illia56/Illia56-Military-Aircraft-Detection"),
        dataset=dict(id="Illia56/Military-Aircraft-Detection", split="uploaded_crop_no_explicit_test_split", observed_classes=43, model_output_classes=46, absent_classes=["J10","KC135","Su25"]),
        qualification="smoke_subset" if args.limit else "uploaded_dataset_full",
        limitations=["No independent test split supplied; overlap with model training data is unverified.", "Uploaded data contains 43 of 46 output classes; J10, KC135, Su25 are absent. Full 46-class logits are retained for Top1/Top5."],
        selection=dict(phase=phase, selected_images=len(samples), expected_images=len(samples)),
        conversion=dict(ranking="native_saved_order", score_type="logits"),
        native_execution=[dict(device=str(device), device_name=device_name(device),
                               torch=torch.__version__, **execution_info(device),
                               dtype=str(next(model.parameters()).dtype))],
        source=dict(ground_truth=dict(kind="class_directory_manifest",
                                             sha256=manifest_hash,
                                             path="dataset_manifest.json"),
                    model_files={name: file_hash(args.model_dir / name) for name in
                                 ("config.json", "preprocessor_config.json", "model.safetensors")}))
    require(len(predictions) == timed_images == len(samples), "Incomplete inference coverage")
    for row in dataset_manifest["samples"]:
        stat = (args.dataset / row["sample_id"]).stat()
        require(stat.st_size == row["size"] and stat.st_mtime_ns == row["mtime_ns"],
                "Dataset changed during inference: " + row["sample_id"])
    publish(args.output, annotation, predictions, metadata)
    write(args.output / "dataset_manifest.json",
          dict(dataset_root=str(args.dataset),
               label_mapping=labels,
               samples=[dict(sample_id=name, label=target,
                             size=(args.dataset / name).stat().st_size,
                             mtime_ns=(args.dataset / name).stat().st_mtime_ns)
                        for name, target in samples]))

    timing = dict(definition="synchronized forward total / actual timed images * 1000; excludes preprocessing, transfers and scoring; includes first forward", phase=phase, device=device_name(device),
                  dtype=str(next(model.parameters()).dtype), batch_size=args.batch_size,
                  forward_seconds=forward_seconds, timed_images=timed_images,
                  mean_forward_ms_per_image=forward_seconds / timed_images * 1000)
    write(args.output / "forward_timing.json", timing)
    print(timing, flush=True)


if __name__ == "__main__":
    main()

