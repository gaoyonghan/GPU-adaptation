"""Run an archived ImageNet validation protocol on MTT S5000."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import math
import os
from pathlib import Path
import re
import shutil
import socket
import sys
import time
import traceback

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from PIL import Image


MODEL = Path(__file__).resolve().parent
REPO = MODEL.parents[3]
HELPERS = MODEL / "inference"
sys.path.insert(0, str(HELPERS))
from classification import file_hash, publish, read, write


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


class Images:
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        sid, target, path, expected = self.rows[index]
        if path.is_symlink():
            raise ValueError(f"Unexpected image symlink: {path}")
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected:
            raise ValueError(f"Image differs from verified ImageNet source: {sid}")
        with Image.open(io.BytesIO(raw)) as image:
            pixels = self.transform(image.convert("RGB"))
        return sid, target, actual, pixels


def inputs(spec):
    dataset = REPO / "dataset"
    root = dataset / "ImageNet-1K"
    mapping = root / "LOC_synset_mapping.txt"
    labels = root / "LOC_val_solution.csv"
    verified = dataset / "imagenet-1k/hf_labels.csv"
    with mapping.open(encoding="utf-8") as source:
        taxonomy = [line.split(maxsplit=1) for line in source if line.strip()]
    classes = {wnid: i for i, (wnid, _) in enumerate(taxonomy)}
    with labels.open(encoding="utf-8-sig", newline="") as source:
        gt = {r["ImageId"]: classes[r["PredictionString"].split()[0]] for r in csv.DictReader(source)}
    with verified.open(encoding="utf-8", newline="") as source:
        digests = {}
        for r in csv.DictReader(source):
            match = re.fullmatch(r"(ILSVRC2012_val_\d{8})(?:_n\d+)?\.JPEG", r["file_name"])
            if not match or match[1] in digests:
                raise ValueError("Verified ImageNet image IDs are not unique")
            digests[match[1]] = r["image_sha256"]
    files = sorted((root / "val").glob("*.JPEG"))
    ids = [path.stem for path in files]
    if (len(classes) != 1000 or len(files) != spec["samples"] or
            set(ids) != set(gt) or set(ids) != set(digests)):
        raise ValueError("The ImageNet image or label scope differs from the archived run")
    rows = [(path.stem, gt[path.stem], path, digests[path.stem]) for path in files]
    cats = [{"id": i, "name": name.strip(), "wnid": wnid}
            for i, (wnid, name) in enumerate(taxonomy)]
    evidence = {str(path.relative_to(REPO)): file_hash(path) for path in (mapping, labels, verified)}
    return rows, cats, evidence


def load_model(spec):
    import torch
    import transformers as hf

    weights = MODEL / "weights" / spec["model_subdir"]
    if spec["loader"] == "timm":
        import timm
        from timm.data import create_transform, resolve_model_data_config
        with torch.device("cpu"):
            model = timm.create_model(spec["architecture"], pretrained=False,
                                      checkpoint_path=str(weights / spec["checkpoint"]), num_classes=1000)
        transform = create_transform(**resolve_model_data_config(model), is_training=False)
        return model, model, transform, str(transform)
    model_class = getattr(hf, spec["loader"])
    kwargs = {"local_files_only": True, "output_loading_info": True}
    if spec.get("eager_attention"):
        kwargs["attn_implementation"] = "eager"
    if spec.get("safetensors_only"):
        kwargs["use_safetensors"] = True
    model, info = model_class.from_pretrained(weights, **kwargs)
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Checkpoint keys differ: {info}")
    if model.config.num_labels != 1000:
        raise ValueError("The checkpoint does not declare 1,000 output classes")
    if spec["processor"] == "deit_tiny_a100":
        from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToTensor
        transform = Compose([Resize(256, interpolation=InterpolationMode.BICUBIC), CenterCrop(224),
                             ToTensor(), Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        process_config = str(transform)
    else:
        processor = getattr(hf, spec["processor"]).from_pretrained(weights, local_files_only=True, use_fast=False)

        def transform(image):
            return processor(images=image, return_tensors="pt")["pixel_values"][0]

        process_config = processor.to_dict()

    def forward(pixels):
        return model(pixel_values=pixels).logits

    return model, forward, transform, process_config


def evaluate(spec, args, output, summary, log):
    from importlib.metadata import version
    import torch
    import torch_musa
    from torch.utils.data import DataLoader

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    musa = torch.musa
    devices = [i for i in range(musa.device_count()) if "S5000" in musa.get_device_name(i)]
    if not devices:
        raise RuntimeError("MTT S5000 is unavailable")
    index = args.device if args.device is not None else max(devices, key=lambda i: musa.mem_get_info(i)[0])
    if index not in devices:
        raise ValueError(f"Invalid S5000 device {index}")
    musa.set_device(index)
    device = torch.device(f"musa:{index}")
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False
    if hasattr(torch.backends.mudnn, "benchmark"):
        torch.backends.mudnn.benchmark = spec["cudnn_benchmark"]
    manifest = MODEL / "weights/a100_weights.sha256"
    weight_hashes = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        entry = MODEL / "weights" / relative
        if entry.resolve() != entry or not entry.is_relative_to(MODEL / "weights") or file_hash(entry) != digest:
            raise ValueError(f"Weight integrity check failed: {relative}")
        weight_hashes[relative] = digest
    rows, categories, data_hashes = inputs(spec)
    batch = spec["batch_size"]
    if args.smoke:
        rows = rows[:batch]
    model, forward, transform, preprocess = load_model(spec)
    model.eval().to(device=device, dtype=torch.float32)
    if any(p.device != device or p.dtype != torch.float32 for p in model.parameters()):
        raise RuntimeError("Model not resident on this MUSA device in FP32")
    settings = {"dtype": "float32", "amp_enabled": False, "tf32_enabled": False,
                "attention": getattr(getattr(model, "config", None), "_attn_implementation", None),
                "execution": "eager", "batch_size": batch, "workers": spec["workers"],
                "warmup_batches": spec["warmup"], "cpu_threads": 1, "cpu_interop_threads": 1,
                "mudnn_benchmark": getattr(torch.backends.mudnn, "benchmark", None), "preprocess": preprocess}
    execution = {"device": str(device), "gpu": musa.get_device_name(index), "host": socket.gethostname(),
                 "python": sys.version.split()[0], "python_executable": sys.executable,
                 "versions": {n: version(n) for n in ("torch", "torch-musa", "transformers", "torchvision", "timm", "Pillow")}}
    summary.update(execution=execution, settings=settings, weights_sha256=weight_hashes,
                   dataset={"name": "ImageNet-1K validation", "root": "dataset/ImageNet-1K",
                            "selected_count": len(rows), "sources_sha256": data_hashes},
                   baseline=spec["baseline"])
    write(output / "summary.json", summary)
    log(f"{execution['gpu']} {device} | batch={batch} workers={spec['workers']} warmup={spec['warmup']} | {len(rows)} images")
    dataset = Images(rows, transform)
    # The original warmed up with the first image repeated across a full batch.
    with torch.inference_mode():
        example = dataset[0][3].unsqueeze(0).repeat(batch, 1, 1, 1).to(device)
        for _ in range(spec["warmup"]):
            warmup = forward(example)
        musa.synchronize(index)
        if warmup.shape != (batch, 1000) or not torch.isfinite(warmup).all().item():
            raise ValueError("Warmup logits are invalid")
        del example, warmup
    loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=spec["workers"],
                        pin_memory=True, pin_memory_device="musa", persistent_workers=spec["workers"] > 0)
    predictions, annotations = [], []
    seconds = event_ms = 0.0
    event_start, event_end = musa.Event(enable_timing=True), musa.Event(enable_timing=True)
    usage_start = time.perf_counter()
    with torch.inference_mode(), (output / "samples.csv").open("w", encoding="utf-8", newline="") as table:
        writer = csv.writer(table)
        writer.writerow(("sample_id", "label", "sha256"))
        for step, (ids, targets, digests, pixels) in enumerate(loader, 1):
            pixels = pixels.to(device, non_blocking=True)
            musa.synchronize(index)
            tick = time.perf_counter()
            event_start.record()
            logits = forward(pixels)
            event_end.record()
            musa.synchronize(index)
            seconds += time.perf_counter() - tick
            event_ms += event_start.elapsed_time(event_end)
            if logits.shape != (len(ids), 1000) or not torch.isfinite(logits).all().item():
                raise ValueError("Invalid full-run logits")
            values, ids_top = logits.topk(5, dim=1)
            for sid, target, digest, ranking, score in zip(
                    ids, targets.tolist(), digests, ids_top.cpu().tolist(), values.cpu().tolist()):
                if (sid, target) != rows[len(predictions)][:2]:
                    raise ValueError("The inference input order changed")
                annotations.append(dict(sample_id=sid, label=target, image_sha256=digest))
                predictions.append(dict(sample_id=sid, prediction=ranking[0], topk=ranking, scores=score))
                writer.writerow((sid, target, digest))
            if step == 1 or step % 25 == 0 or len(predictions) == len(rows):
                summary["evaluated_count"] = len(predictions)
                write(output / "summary.json", summary)
                log(f"Progress {len(predictions)}/{len(rows)}")
    if len(predictions) != len(rows) or step != math.ceil(len(rows) / batch):
        raise ValueError("Incomplete prediction and timing coverage")
    timing = {"forward_seconds": seconds, "forward_ms_per_image": 1000 * seconds / len(rows),
              "musa_event_ms_per_image": event_ms / len(rows), "timed_images": len(rows), "measured_batches": step,
              "wall_seconds": time.perf_counter() - usage_start,
              "scope": "Synchronized MUSA forward; warmup, transfers, data loading and postprocessing excluded"}
    summary["timing"] = timing
    bundle = "standardized_classification"
    publish(output / bundle, {"schema": "model-eval/classification-annotations/v1",
                              "categories": categories, "samples": annotations}, predictions,
            {"model": {"model_id": spec["model_id"]}, "dataset": summary["dataset"], "timing": timing,
             "native_execution": [dict(execution, settings=settings)], "source": {"weights_sha256": weight_hashes},
             "a100_baseline": spec["baseline"], "qualification": "smoke" if args.smoke else "full_a100_eval_split"})
    write(output / "inference_output.json", {"state": "completed", "task": "classification", "bundles": [bundle]})
    log(f"Completed {len(rows)} images | synchronized {timing['forward_ms_per_image']:.4f} ms/image")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int)
    parser.add_argument("--output-dir", type=Path,
                        help="New output directory; defaults to run_001 for the first full run")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    output = (args.output_dir or MODEL / "result/run_001").absolute()
    if args.output_dir is None and args.smoke:
        output = output.with_name(f"smoke_s5000_{time.time_ns()}_{os.getpid()}")
    tmp = (args.smoke and output.parent.parent == Path("/tmp")
           and output.parent.name.startswith("wx-classification-gaoyonghan-"))
    if output.resolve() != output or (output.parent != MODEL / "result" and not tmp):
        parser.error("Use a new run directory under this model's result/")
    spec = read(HELPERS / "spec.json")
    try:
        output.mkdir(exist_ok=False)
    except FileExistsError:
        if args.output_dir is not None or args.smoke:
            raise
        output = output.with_name(f"full_s5000_{time.time_ns()}_{os.getpid()}")
        output.mkdir(exist_ok=False)
    print(f"Output directory: {output}", flush=True)
    summary = {"status": "running", "model_id": spec["model_id"], "scope": "smoke" if args.smoke else "full",
               "started_at": now(), "evaluated_count": 0}
    write(output / "summary.json", summary)
    with (output / "run.log").open("w", encoding="utf-8", buffering=1) as stream:
        def log(message):
            line = f"[{now()}] {message}"
            print(line, flush=True)
            print(line, file=stream)

        try:
            shutil.copytree(HELPERS, output / "source", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copyfile(Path(__file__), output / "source/inference.py")
            evaluate(spec, args, output, summary, log)
            summary["status"] = "completed"
        except BaseException as error:
            summary.update(status="failed", error=f"{type(error).__name__}: {error}")
            log(traceback.format_exc())
            raise
        finally:
            summary["finished_at"] = now()
            write(output / "summary.json", summary)


if __name__ == "__main__":
    main()
