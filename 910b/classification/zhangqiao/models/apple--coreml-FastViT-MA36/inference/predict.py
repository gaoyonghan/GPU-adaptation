#!/usr/bin/env python3
"""Run the local Apple FastViT-MA36 on Ascend NPU and publish a unified bundle."""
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
from timm.data import ImageNetInfo, create_transform, resolve_data_config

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
    sys.path.insert(0, str(Path(__file__).resolve().parent / "ml-fastvit-main"))
    import models
    class_rows = [line.split(maxsplit=1) for line in
                  (args.dataset / "meta/LOC_synset_mapping.txt").read_text(encoding="utf-8").splitlines()]
    require([row[0] for row in class_rows] == ImageNetInfo("imagenet-1k").label_names(),
            "Dataset class order differs from ImageNet-1K model output")
    labels = {i: name for i, (_, name) in enumerate(class_rows)}
    samples = validation_samples(args.dataset, labels)
    phase = "smoke" if args.limit else "full"
    if args.limit:
        samples = [samples[i * len(samples) // args.limit] for i in range(args.limit)]

    model = models.fastvit_ma36(pretrained=False, inference_mode=True)
    checkpoint = torch.load(args.model_dir / "fastvit_ma36_reparam.pth.tar",
                            map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    data_config = resolve_data_config(model.default_cfg)
    require(data_config["input_size"] == (3, 256, 256), "Unexpected input shape")
    processor = create_transform(**data_config, is_training=False)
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
                    images.append(processor(image.convert("RGB")))
            inputs = torch.stack(images).to(device)
            synchronize(device)
            start_forward = perf_counter()
            logits = model(inputs)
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
        model=dict(model_id="apple/coreml-FastViT-MA36", variant="official_pytorch_reparameterized_nondistilled"),
        dataset=dict(id="imagenet-1k", split="validation"),
        qualification="smoke_subset" if args.limit else "official_validation",
        limitations=["Smoke subset used to validate integration"] if args.limit else [],
        selection=dict(phase=phase, selected_images=len(samples), expected_images=len(samples)),
        preprocessing=data_config, conversion=dict(ranking="native_saved_order", score_type="logits"),
        native_execution=[dict(device=str(device), device_name=device_name(device), torch=torch.__version__, dtype=str(next(model.parameters()).dtype), **execution_info(device))],
        source=dict(inference_code={"entrypoint":file_hash(Path(__file__).resolve().parents[1]/"inference.py"),
                                    "worker":file_hash(Path(__file__).resolve())},
                    native_source={str(p.relative_to(Path(__file__).resolve().parent)):file_hash(p)
                                   for p in sorted((Path(__file__).resolve().parent/"ml-fastvit-main/models").rglob("*.py"))},
                    ground_truth={
            "hf_labels.csv": file_hash(args.dataset.parent / "imagenet-1k" / "hf_labels.csv"),
            "class_to_idx.json": file_hash(args.dataset / "meta" / "class_to_idx.json"),
            "LOC_synset_mapping.txt": file_hash(args.dataset / "meta" / "LOC_synset_mapping.txt"),
        },
                    model_files={name: file_hash(args.model_dir / name) for name in
                                 ("fastvit_ma36_reparam.pth.tar",)}))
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

