"""Evaluate the pinned ConvNeXt V2 Huge anime tagger on MTT S5000."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
from functools import partial
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback

for env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[env] = "1"

import numpy as np
from PIL import Image, __version__ as pillow_version
import torch
from torchvision import transforms

MODEL = Path(__file__).resolve().parent
HELPERS = MODEL / "inference"
ROOT = MODEL.parents[3]
sys.path.insert(0, str(HELPERS))
from classification import file_hash, read, write
from danbooru import bundle_records

BEIJING = timezone(timedelta(hours=8))
BATCH = 32
WORKERS = 4
SCHEMA = "model-eval/score-multilabel/v1"


def verify_files(base, files):
    if base != base.resolve():
        raise ValueError(f"Indirect directory: {base}")
    confirmed = {}
    for name, sha256 in files.items():
        path = base / name
        if path != path.resolve() or not path.is_file():
            raise ValueError(f"Missing or indirect input: {path}")
        confirmed[name] = file_hash(path)
        if confirmed[name] != sha256:
            raise ValueError(f"SHA-256 mismatch: {path}")
    return confirmed


class Images:
    def __init__(self, rows, config):
        self.rows = rows
        pad, resize, crop, tensor, norm = config["test"]
        if ([x["type"] for x in config["test"]]
                != ["pad_to_size", "resize", "center_crop", "maybe_to_tensor", "normalize"]
                or pad["size"] != [512, 512] or crop["size"] != [512, 512]
                or pad["interpolation"] != "bilinear"
                or pad["background_color"] != "white"
                or resize["size"] != [512, 512] or resize["interpolation"] != "bicubic"):
            raise ValueError("Published test preprocess changed")
        self.transform = transforms.Compose([
            transforms.Resize(resize["size"], interpolation=transforms.InterpolationMode.BICUBIC,
                              antialias=resize["antialias"]),
            transforms.CenterCrop(crop["size"]),
            transforms.ToTensor(),
            transforms.Normalize(norm["mean"], norm["std"]),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        _, (archive, offset, length) = self.rows[index]
        with archive.open("rb") as stream:
            stream.seek(offset)
            raw = stream.read(length)
        if len(raw) != length:
            raise ValueError(f"Short image read: {archive.name}:{offset}")
        with Image.open(io.BytesIO(raw)) as source:
            image = source.convert("RGB")
            if source.mode in ("RGBA", "LA", "PA") or "transparency" in source.info:
                rgba = source.convert("RGBA")
                image = Image.new("RGB", rgba.size, "white")
                image.paste(rgba, mask=rgba.getchannel("A"))
            ratio = min(512 / image.width, 512 / image.height)
            width, height = (round(n * ratio) for n in image.size)
            resized = image.resize((width, height), Image.Resampling.BILINEAR)
            padded = Image.new("RGB", (512, 512), "white")
            padded.paste(resized, ((512 - width) // 2, (512 - height) // 2))
            pixels = self.transform(padded)
        return index, pixels, hashlib.sha256(raw).hexdigest()


def setup_worker(index, directory):
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    write(directory / f"{index}.json", {"pid": os.getpid(), "intraop": torch.get_num_threads(),
                                        "interop": torch.get_num_interop_threads()})


def read_labels(weight_dir):
    with (weight_dir / "selected_tags.csv").open(encoding="utf-8-sig", newline="") as raw:
        categories = [{"id": i, "name": line["name"], "tag_category": int(line["category"])}
                      for i, line in enumerate(csv.DictReader(raw))]
    if Counter(c["tag_category"] for c in categories) != {0: 9225, 4: 3247, 9: 4}:
        raise ValueError("Published label groups differ")
    general = {c["name"]: c["id"] for c in categories if c["tag_category"] == 0}
    if len(general) != 9225 or len({c["name"] for c in categories}) != len(categories):
        raise ValueError("Ambiguous label mapping")
    return categories, general


def evaluate(run, summary, spec, args, log):
    import timm
    import torch_musa
    from safetensors.torch import load_file

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    musa = torch.musa
    if not musa.is_available():
        raise RuntimeError("No MUSA device")
    devices = [i for i in range(musa.device_count()) if "S5000" in musa.get_device_name(i)]
    index = args.device if args.device is not None else max(devices, key=lambda i: musa.mem_get_info(i)[0])
    if index not in devices:
        raise ValueError(f"Not an MTT S5000 device: {index}")
    musa.set_device(index)
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False
    device = torch.device(f"musa:{index}")

    data = (args.data_dir or ROOT / "dataset" / spec["dataset_dir"]).absolute()
    weights = args.weights_dir.absolute()
    log("Checking pinned model and dataset SHA-256.")
    weight_hashes = verify_files(weights, spec["weight_files"])
    data_hashes = verify_files(data, spec["dataset_files"])
    categories, general = read_labels(weights)
    vocabulary = read(weights / "config.json")
    if (vocabulary["architecture"], vocabulary["num_classes"], vocabulary["tags"]) != (
        "convnextv2_huge", len(categories), [x["name"] for x in categories]
    ):
        raise ValueError("Published architecture or label order differs")
    pairs = list(bundle_records(data, spec["count"]))
    if args.smoke:
        pairs = pairs[:BATCH]
    rows = []
    oov = 0
    for row, _ in pairs:
        tags = set(row["tags"])
        rows.append({"sample_id": row["id"], "labels": sorted(general[tag] for tag in tags if tag in general)})
        oov += len(tags - general.keys())

    net = timm.create_model(vocabulary["architecture"], pretrained=False, num_classes=len(categories),
                            **vocabulary["model_args"])
    net.load_state_dict(load_file(weights / "model.safetensors"), strict=True)
    net.eval().to(device=device, dtype=torch.float32)
    if net.training or any(p.device != device or p.dtype != torch.float32 for p in net.parameters()):
        raise ValueError("Unexpected device or precision for model parameters")
    driver = {}
    if shutil.which("mthreads-gmi"):
        result = subprocess.run(["mthreads-gmi", "--version"], capture_output=True, text=True, timeout=8)
        driver = {"driver_report": (result.stdout or result.stderr).strip()[:1600]}
    summary.update(
        execution={"device": str(device), "gpu": musa.get_device_name(index), "host": socket.gethostname(),
                   "python": sys.version.split()[0], "python_executable": sys.executable,
                   "torch": str(torch.__version__), "torch_musa": str(torch_musa.__version__),
                   "timm": timm.__version__, "pillow": pillow_version, **driver},
        settings={"dtype": "float32", "execution": "eager", "attention": None,
                  "batch_size": BATCH, "workers": WORKERS, "warmup_batches": 1,
                  "cpu_threads": torch.get_num_threads(), "cpu_interop_threads": torch.get_num_interop_threads(),
                  "amp_enabled": False, "tf32_enabled": False, "pixel_values_shape": [3, 512, 512]},
        dataset={"name": spec["dataset_id"], "source": spec["dataset_url"],
                 "revision": spec["dataset_revision"], "split": spec["split"],
                 "expected_count": spec["count"], "selected_count": len(pairs),
                 "out_of_vocabulary_label_assignments": oov, "sha256": data_hashes},
        model_files_sha256=weight_hashes,
    )
    log(f"{musa.get_device_name(index)} | {device} | {len(pairs)} images | FP32 eager, batch {BATCH}, 512×512")
    write(run / "summary.json", summary)
    workers = run / "worker_threads"
    workers.mkdir()
    loader = torch.utils.data.DataLoader(Images(pairs, read(weights / "preprocess.json")), batch_size=BATCH,
                                         shuffle=False, num_workers=WORKERS,
                                         worker_init_fn=partial(setup_worker, directory=workers))
    bundle = run / "standardized_multilabel"
    bundle.mkdir()
    scores = np.lib.format.open_memmap(bundle / "scores.npy", mode="w+", dtype=np.float32,
                                       shape=(len(pairs), len(categories)))
    count, seconds = 0, 0.0
    with torch.inference_mode(), (run / "samples.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("sample_id", "image_sha256", "label_ids"))
        for batch, (indices, pixels, hashes) in enumerate(loader, 1):
            indices = indices.tolist()
            if indices != list(range(count, count + len(indices))) or tuple(pixels.shape[1:]) != (3, 512, 512):
                raise ValueError("Unexpected image order or input shape")
            pixels = pixels.to(device=device, dtype=torch.float32)
            if batch == 1:
                net(pixels)
            musa.synchronize()
            start = time.perf_counter()
            logits = net(pixels)
            musa.synchronize()
            seconds += time.perf_counter() - start
            if logits.shape != (len(indices), len(categories)) or logits.device != device or logits.dtype != torch.float32:
                raise ValueError("Unexpected output shape, device or precision")
            values = logits.cpu().sigmoid().numpy()
            if not np.isfinite(values).all():
                raise ValueError("Non-finite prediction")
            scores[count:count + len(indices)] = values
            for i, digest in zip(indices, hashes):
                row = rows[i]
                row["image_sha256"] = digest
                writer.writerow((row["sample_id"], digest, json.dumps(row["labels"])))
            count += len(indices)
            if batch == 1 or batch % 10 == 0 or count == len(pairs):
                log(f"Progress {count}/{len(pairs)} | {1000 * seconds / count:.4f} ms/image")
    scores.flush()
    del scores
    if count != len(pairs) or batch != math.ceil(count / BATCH):
        raise ValueError("Incomplete inference or timing coverage")
    for index in range(WORKERS):
        record = read(workers / f"{index}.json")
        if (record["intraop"], record["interop"]) != (1, 1):
            raise ValueError("Unexpected worker thread configuration")
    summary.update(evaluated_count=count, timing={
        "forward_seconds": seconds, "timed_images": count, "measured_batches": batch,
        "forward_ms_per_image": 1000 * seconds / count,
        "scope": "Synchronized MUSA forward only, excluding warmup, transfer and postprocessing",
    })
    write(bundle / "annotations.json", {"categories": categories, "samples": rows})
    write(bundle / "protocol.json", {
        "schema": SCHEMA, "scoring_ready": True, "prediction_count": count,
        "completed_sample_ids": [row["sample_id"] for row in rows],
        "artifact_sha256": {name: file_hash(bundle / name) for name in ("annotations.json", "scores.npy")},
        "model": {"model_id": spec["model_id"], "revision": spec["revision"]},
        "dataset": summary["dataset"], "timing": summary["timing"],
        "native_execution": [dict(summary["execution"], settings=summary["settings"])],
        "evaluation": {"category_ids": list(general.values()), "threshold": 0.40},
        "limitations": spec["limitations"],
    })
    write(run / "inference_output.json", {"state": "completed", "task": "classification",
                                        "bundles": [bundle.name]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, help="S5000 device index")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--weights-dir", type=Path, default=MODEL / "weights")
    parser.add_argument("--output-dir", type=Path, default=MODEL / "result/run_001")
    parser.add_argument("--smoke", action="store_true", help="Check one batch of 32")
    args = parser.parse_args()
    run = args.output_dir.absolute()
    scratch = args.smoke and run.parent.parent == Path("/tmp") and run.parent.name.startswith("wx-dbv4-smoke-")
    if run != run.resolve() or (run.parent != MODEL / "result" and not scratch):
        parser.error("Choose a new direct run directory under result/")
    spec = read(HELPERS / "spec.json")
    run.mkdir(exist_ok=False)
    summary = {"model_id": spec["model_id"], "revision": spec["revision"], "status": "running",
               "scope": "smoke" if args.smoke else "full", "started_at": datetime.now(BEIJING).isoformat()}
    write(run / "summary.json", summary)
    with (run / "run.log").open("w", encoding="utf-8") as log_file:
        def log(message):
            line = f"[{datetime.now(BEIJING).isoformat()}] {message}"
            print(line, flush=True)
            print(line, file=log_file, flush=True)
        try:
            shutil.copytree(HELPERS, run / "source", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copyfile(__file__, run / "source/inference.py")
            evaluate(run, summary, spec, args, log)
            summary["status"] = "completed"
            log(f"Completed | {summary['timing']['forward_ms_per_image']:.4f} ms/image")
        except BaseException as error:
            summary.update(status="failed", error=f"{type(error).__name__}: {error}")
            log(traceback.format_exc())
            raise
        finally:
            summary["finished_at"] = datetime.now(BEIJING).isoformat()
            write(run / "summary.json", summary)


if __name__ == "__main__":
    main()
