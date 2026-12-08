#!/usr/bin/env python3
"""Run the local timm ViT-B/16 AugReg on Ascend NPU and publish a unified bundle."""
import argparse
import csv
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from time import perf_counter

import timm
import torch
import torch_npu
from device_runtime import select_device, synchronize, device_name, execution_info
from PIL import Image
from safetensors.torch import load_file
from timm.data import ImageNetInfo, create_transform, resolve_model_data_config

TASK_DIR = next(parent for parent in Path(__file__).resolve().parents if (parent / "evaluate.py").is_file())
sys.path.insert(0,str(TASK_DIR))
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
    parser.add_argument("--device",default="npu:0")
    args = parser.parse_args()
    require(args.batch_size > 0 and 0 <= args.limit < 50000, "Invalid batch size or smoke limit")
    args.output.mkdir(parents=True, exist_ok=False)
    device = select_device(args.device)
    config = read(args.model_dir / "config.json")
    labels = {i: name for i, (_, name) in enumerate(
        line.split(maxsplit=1) for line in
        (args.dataset / "meta/LOC_synset_mapping.txt").read_text(encoding="utf-8").splitlines())}
    samples = validation_samples(args.dataset, labels)
    phase = "smoke" if args.limit else "full"
    if args.limit:
        require(args.limit <= len(samples), "Smoke sample count exceeds validation set")
        samples = [samples[i * len(samples) // args.limit] for i in range(args.limit)]

    output_synsets = ImageNetInfo("imagenet-21k-goog").label_names()
    output_index = {name: i for i, name in enumerate(output_synsets)}
    require(len(output_index) == len(output_synsets) == config["num_classes"] == 21843,
            "Unexpected native class space")
    dataset_indices = read(args.dataset / "meta/class_to_idx.json")
    missing = sorted(set(dataset_indices) - set(output_index))
    require(missing == ["n04399382"], f"Unexpected unmapped synsets: {missing}")
    native_ids = [output_index.get(synset) for synset in sorted(dataset_indices, key=dataset_indices.get)]
    mapped_ids = [i for i, native_id in enumerate(native_ids) if native_id is not None]
    require(len({native_ids[i] for i in mapped_ids}) == len(mapped_ids) == 999,
            "Incomplete or ambiguous class mapping")
    columns = torch.tensor([native_ids[i] for i in mapped_ids], dtype=torch.long, device=device)
    scored_samples = [(name, target) for name, target in samples if native_ids[target] is not None]
    require(bool(scored_samples) and (args.limit or len(scored_samples) == 49950),
            "Unexpected mapped evaluation scope")
    model = timm.create_model(config["architecture"], pretrained=False,
                              num_classes=config["num_classes"], global_pool=config["global_pool"],
                              pretrained_cfg_overlay=config["pretrained_cfg"])
    model.load_state_dict(load_file(args.model_dir / "model.safetensors"), strict=True)
    processor = create_transform(**resolve_model_data_config(model), is_training=False)
    model = model.eval().to(device)

    native_annotation = dict(schema="model-eval/classification-annotations/v1",
                             categories=[dict(id=i, name=name) for i, name in enumerate(output_synsets)],
                             samples=[dict(sample_id=name, label=native_ids[target]) for name, target in scored_samples])
    restricted_annotation = dict(schema="model-eval/classification-annotations/v1",
                                 categories=[dict(id=i, name=labels[i]) for i in mapped_ids],
                                 samples=[dict(sample_id=name, label=target) for name, target in scored_samples])
    restricted_predictions = []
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
            require(logits.device.type == device.type and logits.shape == (len(batch), config["num_classes"]),
                    "Unexpected logits device or shape")
            for output, rows in ((logits, predictions),
                                 (logits.index_select(1, columns), restricted_predictions)):
                scores, topk = output.topk(5, dim=1)
                for (name, target), ranking, values in zip(batch, topk.cpu().tolist(), scores.cpu().tolist()):
                    if native_ids[target] is None:
                        continue
                    if rows is restricted_predictions:
                        ranking = [mapped_ids[i] for i in ranking]
                    rows.append(dict(sample_id=name, prediction=ranking[0], topk=ranking, scores=values))
            if start == 0 or timed_images == len(samples) or start // args.batch_size % 100 == 0:
                print(f"{device.type.upper()} inference {timed_images}/{len(samples)}", flush=True)

    metadata = dict(
        model=dict(model_id="timm/vit_base_patch16_224.augreg_in21k"),
        dataset=dict(id="imagenet-1k", split="validation"),
        qualification="smoke_subset" if args.limit else "synset_mapped_validation_subset",
        limitations=["Synset n04399382 has no native class and is excluded from scoring."],
        selection=dict(phase=phase, inferred_images=len(samples), scored_images=len(scored_samples),
                       excluded_images=len(samples) - len(scored_samples), unmapped_synsets=missing),
        conversion=dict(ranking="native_saved_order", score_type="logits"),
        native_execution=[dict(device=str(device),device_name=device_name(device),torch=torch.__version__,timm=timm.__version__,dtype=str(next(model.parameters()).dtype),**execution_info(device))],
        preprocessing=resolve_model_data_config(model),
        source=dict(inference_code={"entrypoint":file_hash(Path(__file__).resolve().parents[1]/"inference.py"),
                                    "worker":file_hash(Path(__file__).resolve())},
                    ground_truth={
            "hf_labels.csv": file_hash(args.dataset.parent / "imagenet-1k" / "hf_labels.csv"),
            "class_to_idx.json": file_hash(args.dataset / "meta" / "class_to_idx.json"),
            "LOC_synset_mapping.txt": file_hash(args.dataset / "meta" / "LOC_synset_mapping.txt"),
        },
                    model_files={name: file_hash(args.model_dir / name) for name in
                                 ("config.json", "model.safetensors")}))
    write(args.output / "class_mapping.json",
          dict(label_space="imagenet-21k-goog", imagenet1k_id_to_model_id=native_ids))
    for folder, annotation, rows, restricted in (
        ("global-21843", native_annotation, predictions, False),
        ("restricted-999", restricted_annotation, restricted_predictions, True),
    ):
        bundle = args.output / folder
        bundle_metadata = dict(metadata, conversion=dict(
            metadata["conversion"], restricted_candidates=restricted,
            ranking="restricted_to_999_mapped_imagenet1k_classes" if restricted else "native_global_21843",
            mapping_sha256=file_hash(args.output / "class_mapping.json")))
        publish(bundle, annotation, rows, bundle_metadata)
        print("Published bundle: "+str(bundle),flush=True)
    timing = dict(definition="synchronized model forward total / all inferred images * 1000; includes unmapped-class images; excludes CPU preprocessing, copies and scoring", phase=phase, device=device_name(device),
                  dtype=str(next(model.parameters()).dtype), batch_size=args.batch_size,
                  forward_seconds=forward_seconds, timed_images=timed_images,
                  mean_forward_ms_per_image=forward_seconds / timed_images * 1000)
    write(args.output / "forward_timing.json", timing)
    print(timing, flush=True)


if __name__ == "__main__":
    main()

