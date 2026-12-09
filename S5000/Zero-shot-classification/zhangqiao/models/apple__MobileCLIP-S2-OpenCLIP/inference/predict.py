"""Run MobileCLIP-S2 zero-shot ImageNet classification on MUSA."""

import argparse
import csv
import hashlib
import io
import json
import os
import runpy
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

MODEL = Path(__file__).resolve().parents[1]
OWNER = MODEL.parents[1]
PROJECT = OWNER.parents[1]
INDEX = OWNER / "dataset_indexes/imagenet1k_validation"
MODEL_ID = "apple/MobileCLIP-S2-OpenCLIP"
WEIGHT_SHA = "8fe1e29df4c96fce3b79a66bb13c9adb7f810a2103979b744e257fcbc6cc5c9f"
MANIFEST_SHA = "f7736117da2825dc0c721dcd41b28d8ea0dccd045acf7b9eb85c0c510748d0b5"


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def bind_data(dataset):
    spec = read(INDEX / "dataset.json")
    config = read(MODEL / "model_config.json")
    if spec["source"] != config["official_dataset"]:
        raise ValueError("ImageNet source revision mismatch")
    for name, sha in spec["artifact_sha256"].items():
        if digest(INDEX / name) != sha:
            raise ValueError("Frozen index checksum mismatch: " + name)
    manifest = dataset / "hf_labels.csv"
    if digest(manifest) != MANIFEST_SHA:
        raise ValueError("ImageNet CSV differs from the prepared official validation manifest")
    categories = read(INDEX / "classes.json")
    if [c["id"] for c in categories] != list(range(1000)):
        raise ValueError("Expected 1,000 canonical ImageNet class IDs")
    rows = []
    filenames = set()
    with manifest.open(newline="", encoding="utf-8-sig") as labels, (
        INDEX / "samples.jsonl"
    ).open(encoding="utf-8") as index:
        for label, line in zip(csv.DictReader(labels), index, strict=True):
            sample = json.loads(line)
            actual = (int(label["class_id"]), label["source_shard"], int(label["source_row"]))
            expected = (sample["label"], Path(sample["image"]["path"]).name, sample["image"]["row"])
            name = label["file_name"]
            if actual != expected or Path(name).name != name or name in filenames:
                raise ValueError("ImageNet sample mapping mismatch: " + name)
            filenames.add(name)
            rows.append((sample["sample_id"], sample["label"], str(dataset / "val" / name), label["image_sha256"]))
    if len(rows) != 50000 or Counter(r[1] for r in rows) != {i: 50 for i in range(1000)}:
        raise ValueError("Expected all 50,000 ImageNet validation images")
    return rows, categories, spec["source"]


class ImageDataset:
    def __init__(self, rows, preprocess):
        self.rows = rows
        self.preprocess = preprocess

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from PIL import Image

        sid, label, path, expected = self.rows[index]
        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Image checksum mismatch: " + path)
        with Image.open(io.BytesIO(data)) as image:
            pixels = self.preprocess(image.convert("RGB"))
        return sid, label, pixels


def build_classifier(model, tokenizer, device, text_batch_size):
    import torch

    directory = Path(__file__).parent
    labels = runpy.run_path(str(directory / "class_names.py"))["CLIP_IMAGENET_CLASS_NAMES"]
    templates = runpy.run_path(str(directory / "prompt_templates.py"))["CLIP_PAPER_PROMPT_TEMPLATES"]
    if len(labels) != 1000 or len(templates) != 81 or templates[-1] != "{}":
        raise ValueError("CLIP 80 prompt protocol changed")
    prompts = [template.format(label) for label in labels for template in templates[:-1]]
    features = []
    for start in range(0, len(prompts), text_batch_size):
        tokens = tokenizer(prompts[start : start + text_batch_size]).to(device)
        with torch.inference_mode(), torch.autocast("musa", dtype=torch.float16):
            encoded = model.encode_text(tokens)
        features.append(torch.nn.functional.normalize(encoded.float(), dim=-1).cpu())
        done = start + len(tokens)
        if start == 0 or done == len(prompts) or done // text_batch_size % 20 == 0:
            print(f"Text prompts {done}/{len(prompts)}", flush=True)
    averaged = torch.cat(features).reshape(1000, 80, -1).mean(dim=1)
    return torch.nn.functional.normalize(averaged, dim=-1).to(device)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, default=PROJECT / "dataset/imagenet-1k")
    cli.add_argument("--device", default="musa:0")
    cli.add_argument("--runtime", choices=["native"], default="native")
    cli.add_argument("--phase", choices=["smoke", "full"], default="full")
    cli.add_argument("--batch-size", type=int, default=32)
    cli.add_argument("--text-batch-size", type=int, default=512)
    cli.add_argument("--output-root", type=Path, default=MODEL / "result/run_001")
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--check-inputs", action="store_true")
    args = cli.parse_args()
    if args.batch_size != 32 or args.text_batch_size < 1 or args.workers < 0:
        cli.error("Expected batch-size 32, positive text batch size and nonnegative workers")
    output = (MODEL / args.output_root).resolve()
    if output.parent != MODEL / "result" or output.exists():
        cli.error("Choose a new output directory directly inside result/")
    config = read(MODEL / "model_config.json")
    weights = MODEL / "weights"
    checkpoint = weights / "open_clip_model.safetensors"
    if read(weights / "download_receipt.json")["revision"] != config["revision"] or digest(checkpoint) != WEIGHT_SHA:
        raise ValueError("Checkpoint revision or SHA256 differs from the MLU590 reference")
    rows, categories, dataset_spec = bind_data(args.dataset.resolve())
    print(f"Validated checkpoint and all {len(rows)} label bindings", flush=True)
    if args.check_inputs:
        return 0
    if args.phase == "smoke":
        rows = rows[:32]

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    sys.path.insert(0, str(OWNER))
    sys.path.insert(0, str(MODEL / "inference/vendor"))
    import open_clip
    import timm
    import torch
    import torch_musa  # noqa: F401 -- registers the MUSA backend
    from shared.classification_contract import publish, write
    from torch.utils.data import DataLoader

    device = torch.device(args.device)
    if device.type != "musa" or device.index is None:
        cli.error("Use --device musa:N")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.musa.set_device(device)
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False
    settings = read(weights / "open_clip_config.json")
    preprocess_cfg = settings["preprocess_cfg"]
    with tempfile.TemporaryDirectory(prefix="mobileclip-config-") as temporary:
        config_dir = Path(temporary)
        name = "MobileCLIP-S2-local"
        (config_dir / f"{name}.json").write_text(json.dumps(settings["model_cfg"]))
        open_clip.add_model_config(config_dir)
        model, _, preprocess = open_clip.create_model_and_transforms(
            name, pretrained=None, precision="fp16", device=device,
            pretrained_image=False, pretrained_text=False,
            image_mean=tuple(preprocess_cfg["mean"]), image_std=tuple(preprocess_cfg["std"]),
            image_interpolation=preprocess_cfg["interpolation"], image_resize_mode=preprocess_cfg["resize_mode"],
        )
        open_clip.load_checkpoint(model, str(checkpoint), strict=True)
        tokenizer = open_clip.get_tokenizer(name)
    model.eval()
    print(device, torch.musa.get_device_name(device), preprocess, flush=True)
    classifier = build_classifier(model, tokenizer, device, args.text_batch_size)
    options = {"multiprocessing_context": "spawn"} if args.workers else {}
    loader = DataLoader(ImageDataset(rows, preprocess), batch_size=args.batch_size, num_workers=args.workers, **options)
    predictions, samples = [], []
    seconds = 0.0
    with torch.inference_mode():
        for ids, labels, pixels in loader:
            pixels = pixels.to(device)
            torch.musa.synchronize(device)
            start = time.perf_counter()
            with torch.autocast("musa", dtype=torch.float16):
                features = model.encode_image(pixels)
            torch.musa.synchronize(device)
            seconds += time.perf_counter() - start
            similarity = torch.nn.functional.normalize(features.float(), dim=-1) @ classifier.T
            values, indices = similarity.topk(1, dim=1)
            for sid, label, rank, score in zip(ids, labels.tolist(), indices.cpu().tolist(), values.cpu().tolist(), strict=True):
                samples.append(dict(sample_id=sid, label=label))
                predictions.append(dict(sample_id=sid, prediction=rank[0], topk=rank, scores=score))
            if len(samples) % 1024 == 0 or len(samples) == len(rows):
                print(f"ImageNet {len(samples)}/{len(rows)}", flush=True)
    if len(samples) != len(rows):
        raise RuntimeError("Incomplete inference")
    output.mkdir()
    publish(output / "scoring", dict(categories=categories, samples=samples), predictions, dict(
        model=MODEL_ID, dataset=dataset_spec, qualification=args.phase, revision=config["revision"]
    ))
    del model
    timing = dict(
        state="completed", status="inference_completed", phase=args.phase, model_id=MODEL_ID, revision=config["revision"],
        sample_count=len(samples), class_count=1000, precision="fp16", device=str(device),
        accelerator=torch.musa.get_device_name(device), torch=torch.__version__, open_clip=open_clip.__version__,
        timm=timm.__version__, batch_size=args.batch_size, text_batch_size=args.text_batch_size,
        weight_sha256=WEIGHT_SHA, dataset_manifest_sha256=MANIFEST_SHA, prompt_protocol="clip_80",
        forward_seconds=seconds, timed_images=len(samples), mean_forward_ms_per_image=seconds*1000/len(samples),
        timing_scope="Synchronized image encoder forward only, including first batch",
        scoring_sha256={n:digest(output/"scoring"/n) for n in ("annotations.json","predictions.json","protocol.json")},
    )
    write(output / "run_metadata.json", timing)
    write(output / "forward_timing.json", timing)
    write(output / "inference_output.json", dict(state="completed", task="zero_shot_image_classification", bundles=["scoring"], phase=args.phase))
    print(json.dumps(timing, indent=2), flush=True)
    return 0
