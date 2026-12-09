"""Run the pinned S5000 classification experiment for this model."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import functools
import hashlib
import io
import math
import os
from pathlib import Path
import shutil
import socket
import sys
import time
import traceback

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

from PIL import Image

MODEL = Path(__file__).resolve().parent
REPO = MODEL.parents[3]
HELPERS = MODEL / "inference"
sys.path.insert(0, str(HELPERS))
from classification import file_hash, publish, read, write
from eval_data import direct, hashes, records

BATCH_SIZE = 32
WORKERS = 4
BEIJING = timezone(timedelta(hours=8))


def now():
    return datetime.now(BEIJING).isoformat()


class Images:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        sid, label, source, expected = self.rows[index]
        raw = source if isinstance(source, bytes) else direct(source).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if expected is not None and sha != expected:
            raise ValueError(f"Image content does not match verified manifest: {sid}")
        with Image.open(io.BytesIO(raw)) as image:
            return sid, label, sha, image.convert("RGB")


class Collator:
    def __init__(self, processor, transform):
        self.processor = processor
        self.transform = transform

    def __call__(self, rows):
        import torch
        ids, labels, digests, images = zip(*rows)
        if self.processor is not None:
            tensor = self.processor(list(images), return_tensors="pt")["pixel_values"]
        else:
            tensor = torch.stack([self.transform(image) for image in images])
        return ids, labels, digests, tensor


def worker_init(index, location):
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    write(location / f"{index}.json", {
        "pid": os.getpid(), "intraop": torch.get_num_threads(),
        "interop": torch.get_num_interop_threads(),
    })


def make_model(spec, weights, config):
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    processor = transform = None
    loader = spec["loader"]
    if loader == "timm":
        import timm
        from safetensors.torch import load_file
        from timm.data import ImageNetInfo, create_transform
        timm.layers.set_fused_attn(False)
        model = timm.create_model(config["architecture"], pretrained=False, num_classes=config["num_classes"])
        model.load_state_dict(load_file(weights / "model.safetensors"), strict=True)
        info = ImageNetInfo()
        labels = {i: info.index_to_description(i) for i in range(config["num_classes"])}
        input_config = config["pretrained_cfg"]
        transform = create_transform(is_training=False, **{
            k: input_config[k] for k in ("input_size", "mean", "std", "interpolation", "crop_pct", "crop_mode")
        })
        def forward(tensor):
            return model(tensor)
    else:
        safetensors = "model.safetensors" in spec["weight_files"]
        options = dict(local_files_only=True, use_safetensors=safetensors, output_loading_info=True)
        if loader == "mamba":
            from mambavision_local.modeling_mambavision import MambaVisionModelForImageClassification
            from timm.data import create_transform
            model, info = MambaVisionModelForImageClassification.from_pretrained(weights, **options)
            input_config = {k: config[k] for k in ("mean", "std", "crop_mode", "crop_pct")}
            transform = create_transform(is_training=False, input_size=(3, 224, 224), **input_config)
            def forward(tensor):
                return model(tensor)["logits"]
        else:
            if config["model_type"] in ("vit", "beit", "deit", "siglip", "siglip2"):
                options["attn_implementation"] = "eager"
            classifier = AutoModelForImageClassification
            if config["architectures"] == ["DeiTForImageClassificationWithTeacher"]:
                from transformers import DeiTForImageClassificationWithTeacher
                classifier = DeiTForImageClassificationWithTeacher
            model, info = classifier.from_pretrained(weights, **options)
            if config["model_type"] == "siglip":
                from transformers.models.siglip.modeling_siglip import SiglipAttention
                layers = [layer for layer in model.modules() if isinstance(layer, SiglipAttention)]
                for layer in layers:
                    layer.config._attn_implementation = "eager"
                if not layers or any(layer.config._attn_implementation != "eager" for layer in layers):
                    raise RuntimeError("SigLIP vision layers must use eager attention")
            processor = AutoImageProcessor.from_pretrained(weights, local_files_only=True, use_fast=False)
            def forward(tensor):
                return model(pixel_values=tensor).logits
        if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Checkpoint keys differ: {info}")
        labels = {int(k): v for k, v in config["id2label"].items()}
    for layer in model.modules():
        if hasattr(layer, "fused_attn"):
            layer.fused_attn = False
    if sorted(labels) != list(range(len(labels))) or len(labels) != spec["classes"]:
        raise ValueError("Checkpoint classifier label indices differ")
    return model, forward, labels, Collator(processor, transform)


def evaluate(spec, args, output, summary, log):
    import torch
    import torch_musa
    import transformers
    import timm
    import torchvision
    from torch.utils.data import DataLoader

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    musa = torch.musa
    if not musa.is_available():
        raise RuntimeError("MUSA unavailable")
    devices = [i for i in range(musa.device_count()) if "S5000" in musa.get_device_name(i)]
    index = args.device if args.device is not None else max(devices, key=lambda i: musa.mem_get_info(i)[0])
    if index not in devices:
        raise ValueError(f"Device {index} is not MTT S5000")
    musa.set_device(index)
    device = torch.device(f"musa:{index}")
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False
    if musa.mem_get_info(index)[0] < 8 * 1024**3:
        raise RuntimeError(f"Insufficient free memory on {device}")
    weights = MODEL / "weights"
    file_hashes = hashes(weights, spec["weight_files"])
    config = read(weights / "config.json")
    model, forward, labels, collator = make_model(spec, weights, config)
    rows, data_hashes, notes = records(REPO / "dataset", labels, spec)
    if args.smoke:
        rows = rows[:BATCH_SIZE]
    model.eval().to(device=device, dtype=torch.float32)
    if model.training or any(p.device != device or p.dtype != torch.float32 for p in model.parameters()):
        raise RuntimeError("Model parameters do not match the FP32 evaluation device")
    log(f"{musa.get_device_name(index)} | {device} | {len(rows)} images | FP32 eager, batch {BATCH_SIZE}")
    summary.update(
        execution={"device": str(device), "gpu": str(musa.get_device_name(index)), "host": socket.gethostname(),
                   "python": sys.version.split()[0], "python_executable": sys.executable,
                   "torch": str(torch.__version__), "torch_musa": str(torch_musa.__version__),
                   "torchvision": str(torchvision.__version__), "transformers": transformers.__version__,
                   "timm": timm.__version__},
        settings={"dtype": "float32", "execution": "eager", "attention": "eager",
                  "batch_size": BATCH_SIZE, "workers": WORKERS, "cpu_threads": torch.get_num_threads(),
                  "cpu_interop_threads": torch.get_num_interop_threads(), "warmup_batches": 1,
                  "amp_enabled": False, "tf32_enabled": False},
        dataset={"name": spec["dataset"], "split": spec["split"], "source": spec["dataset_source"],
                 "expected_count": spec["count"], "selected_count": len(rows), "sha256": data_hashes, **notes},
        model_files_sha256=file_hashes,
    )
    write(output / "summary.json", summary)
    evidence = output / "worker_threads"
    evidence.mkdir()
    dataset = Images(rows)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collator,
                        num_workers=WORKERS, worker_init_fn=functools.partial(worker_init, location=evidence))
    annotations, predictions = [], []
    seconds = 0.0
    with torch.inference_mode(), (output / "samples.csv").open("w", newline="", encoding="utf-8") as sample_file:
        writer = csv.writer(sample_file)
        writer.writerow(("sample_id", "label", "sha256"))
        for batches, (ids, targets, digests, pixels) in enumerate(loader, 1):
            image_size = spec.get("image_size", 224)
            if tuple(pixels.shape[1:]) != (3, image_size, image_size):
                raise ValueError(f"Unexpected model input size: {tuple(pixels.shape)}")
            tensors = pixels.to(device=device, dtype=torch.float32)
            if batches == 1:
                summary["settings"]["pixel_values_shape"] = list(pixels.shape[1:])
                warmup = forward(tensors)
                musa.synchronize()
                if warmup.shape != (len(ids), len(labels)) or not torch.isfinite(warmup).all().item():
                    raise ValueError("Unexpected warmup output")
                del warmup
            musa.synchronize()
            start = time.perf_counter()
            logits = forward(tensors)
            musa.synchronize()
            seconds += time.perf_counter() - start
            if logits.shape != (len(ids), len(labels)) or logits.device != device or logits.dtype != torch.float32:
                raise ValueError("Unexpected output shape, device or dtype")
            logits = logits.cpu()
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite logits")
            ranks = logits.argsort(dim=1, descending=True, stable=True)[:, :min(5, len(labels))]
            scores = logits.softmax(dim=1).gather(1, ranks)
            for sid, target, digest, rank, score in zip(ids, targets, digests, ranks.tolist(), scores.tolist()):
                if (sid, target) != rows[len(predictions)][:2]:
                    raise ValueError("Sample order changed")
                annotations.append(dict(sample_id=sid, label=target, image_sha256=digest))
                predictions.append(dict(sample_id=sid, prediction=rank[0], topk=rank, scores=score))
                writer.writerow((sid, target, digest))
            if batches == 1 or batches % 20 == 0 or len(predictions) == len(rows):
                summary["evaluated_count"] = len(predictions)
                summary["elapsed_forward_ms_per_image"] = 1000 * seconds / len(predictions)
                log(f"Progress {len(predictions)}/{len(rows)}")
    if len(predictions) != len(rows) or batches != math.ceil(len(rows) / BATCH_SIZE):
        raise ValueError("Prediction or timing coverage differs")
    worker_records = [read(evidence / f"{i}.json") for i in range(WORKERS)]
    if any((entry["intraop"], entry["interop"]) != (1, 1) for entry in worker_records):
        raise ValueError("Worker thread settings differ from 1/1")
    summary["timing"] = {
        "forward_seconds": seconds, "timed_images": len(rows), "measured_batches": batches,
        "forward_ms_per_image": 1000 * seconds / len(rows),
        "scope": "Synchronized MUSA forward only; excludes warmup, transfer, preparation and postprocessing",
    }
    bundle = "standardized_classification"
    publish(output / bundle, {
        "schema": "model-eval/classification-annotations/v1",
        "categories": [{"id": i, "name": labels[i]} for i in sorted(labels)],
        "samples": annotations,
    }, predictions, {
        "model": {"model_id": spec["model_id"], "revision": spec["revision"]},
        "dataset": summary["dataset"], "timing": summary["timing"],
        "native_execution": [dict(summary["execution"], settings=summary["settings"])],
        "source": {"model_file_sha256": file_hashes, "inference_source_sha256": file_hash(Path(__file__))},
        "qualification": "32-image smoke only" if args.smoke else "complete pinned split",
        "limitations": spec["limitations"],
    })
    write(output / "inference_output.json", {"state": "completed", "task": "classification", "bundles": [bundle]})
    log(f"Completed | {len(rows)} | {summary['timing']['forward_ms_per_image']:.4f} ms/image")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, help="MUSA card index, default selects available memory")
    parser.add_argument("--output-dir", type=Path, default=MODEL / "result/run_001")
    parser.add_argument("--smoke", action="store_true", help="Function check on the first batch of 32")
    args = parser.parse_args()
    output = args.output_dir.absolute()
    scratch = args.smoke and output.parent.parent == Path("/tmp") and output.parent.name.startswith("wx14-smoke-")
    if output.resolve() != output or (output.parent != MODEL / "result" and not scratch):
        parser.error("Use a new run directory directly under the model's result directory")
    spec = read(HELPERS / "spec.json")
    output.mkdir(exist_ok=False)
    summary = {"status": "running", "model_id": spec["model_id"], "revision": spec["revision"],
               "started_at": now(), "scope": "smoke" if args.smoke else "full", "evaluated_count": 0}
    write(output / "summary.json", summary)
    with (output / "run.log").open("w", encoding="utf-8") as stream:
        def log(message):
            line = f"[{now()}] {message}"
            print(line, flush=True)
            print(line, file=stream, flush=True)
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
