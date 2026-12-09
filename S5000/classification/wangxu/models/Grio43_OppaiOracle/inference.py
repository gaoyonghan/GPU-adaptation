"""Run a pinned single-label classification validation set on MTT S5000."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import zipfile

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

from PIL import Image, __version__ as pillow_version

MODEL = Path(__file__).resolve().parent
REPO = MODEL.parents[3]
HELPERS = MODEL / "inference"
sys.path.insert(0, str(HELPERS))
from classification import file_hash, publish, read, write

BATCH = 32
WORKERS = 4
FACE_LABELS = {"Real": 0, "Fake": 1}
BEIJING = timezone(timedelta(hours=8))


def verified_files(base, sources):
    hashes = {}
    for name, expected in sources.items():
        path = base / name
        if path.is_symlink() or path.resolve() != path or not path.is_file():
            raise ValueError(f"Missing or indirect input: {path}")
        if len(expected) == 40:
            data = path.read_bytes()
            header = f"blob {len(data)}\0".encode("ascii")
            if hashlib.sha1(header + data).hexdigest() != expected:
                raise ValueError(f"Git blob hash differs: {path}")
            hashes[name] = hashlib.sha256(data).hexdigest()
        else:
            hashes[name] = file_hash(path)
            if hashes[name] != expected:
                raise ValueError(f"SHA-256 differs: {path}")
    return hashes


def load_plant(root, label2id):
    mapping = read(HELPERS / "plant_labels.json")
    if set(mapping.values()) != set(label2id) or len(mapping) != 38:
        raise ValueError("PlantVillage mapping does not match the 38 model labels")
    with zipfile.ZipFile(root / "data.zip") as archive:
        names = set(archive.namelist())
    rows = []
    for name in (root / "splits/color_test.txt").read_text(encoding="utf-8").splitlines():
        if not name.strip():
            continue
        parts = name.split("/")
        if len(parts) != 4 or parts[:2] != ["raw", "color"] or name not in names:
            raise ValueError(f"Official PlantVillage color test image missing: {name}")
        rows.append((name, label2id[mapping[parts[2]]], name))
    return rows


def load_faces(root, spec, label2id):
    import pyarrow.parquet as pq

    rows = []
    for shard in sorted(spec["dataset_files"]):
        path = root / shard
        parquet = pq.ParquetFile(path)
        features = json.loads(parquet.schema_arrow.metadata[b"huggingface"])["info"]["features"]
        names = features["label"]["names"]
        if len(names) != 2 or {name.casefold() for name in names} != {"real", "fake"}:
            raise ValueError(f"Unexpected label mapping in {path}")
        offset = 0
        for batch in parquet.iter_batches(columns=["image", "label"], batch_size=256):
            images = batch.column(0)
            for index, value in enumerate(batch.column(1).to_pylist()):
                if type(value) is not int or not 0 <= value < len(names):
                    raise ValueError("Invalid face label")
                label = label2id[names[value].title()]
                raw = images[index].as_py()["bytes"]
                if not raw:
                    raise ValueError(f"Missing embedded image bytes in {shard}:{offset}")
                rows.append((f"{Path(shard).name}:{offset:05d}", label, raw))
                offset += 1
    if Counter(row[1] for row in rows) != {0: 10000, 1: 10000}:
        raise ValueError("Face test split requires 10,000 real and 10,000 fake")
    return rows


class Images:
    def __init__(self, root, rows, zipped):
        self.root = root
        self.rows = rows
        self.zipped = zipped
        self.archive = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        sample_id, label, raw = self.rows[index]
        if self.zipped:
            if self.archive is None:
                self.archive = zipfile.ZipFile(self.root / "data.zip")
            raw = self.archive.read(raw)
        with Image.open(io.BytesIO(raw)) as image:
            rgb = image.convert("RGB")
        return sample_id, label, hashlib.sha256(raw).hexdigest(), rgb


class PreprocessBatch:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, rows):
        ids, labels, hashes, images = zip(*rows)
        pixels = self.processor(list(images), return_tensors="pt")["pixel_values"]
        return ids, labels, hashes, pixels


def setup_worker(_worker_id):
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)


def evaluate(run, summary, spec, gpu_index, data_dir, weight_dir):
    import torch
    import torch_musa
    from torch.utils.data import DataLoader
    import transformers
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageClassification

    if not torch.musa.is_available() or not 0 <= gpu_index < torch.musa.device_count():
        raise RuntimeError(f"MUSA device {gpu_index} unavailable")
    torch.musa.set_device(gpu_index)
    device = torch.device(f"musa:{gpu_index}")
    gpu = torch.musa.get_device_name(gpu_index)
    if "S5000" not in gpu:
        raise RuntimeError(f"Expected MTT S5000, found {gpu}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for backend in (getattr(getattr(torch.backends, "musa", None), "matmul", None),
                    getattr(torch.backends, "mudnn", None)):
        if hasattr(backend, "allow_tf32"):
            backend.allow_tf32 = False
    if weight_dir.resolve() != weight_dir or data_dir.resolve() != data_dir:
        raise ValueError("Data and weight directories must not use symlinks")
    weight_hashes = verified_files(weight_dir, spec["weight_files"])
    data_hashes = verified_files(data_dir, spec["dataset_files"])
    summary.update(
        dataset={"name": spec["dataset_dir"], "source": spec["dataset_url"],
                 "revision": spec["dataset_revision"], "split": spec["split"],
                 "selected_count": spec["count"], "sha256": data_hashes},
        execution={"device": str(device), "gpu": gpu, "python": sys.version.split()[0],
                   "python_executable": sys.executable, "host": socket.gethostname(),
                   "torch": str(torch.__version__), "torch_musa": importlib.metadata.version("torch-musa"),
                   "transformers": transformers.__version__, "pillow": pillow_version},
        settings={"dtype": "float32", "execution": "eager",
                  "attention": None if spec["kind"] == "plant" else "eager",
                  "batch_size": BATCH, "workers": WORKERS, "warmup_batches": 1,
                  "cpu_threads": 1, "cpu_interop_threads": 1, "amp_enabled": False,
                  "tf32_enabled": False},
        model_files_sha256=weight_hashes,
    )
    try:
        versions = subprocess.run(["mthreads-gmi", "--version"], capture_output=True, text=True, timeout=8)
        summary["execution"]["driver_report"] = (versions.stdout or versions.stderr).strip()[:1600]
    except (OSError, subprocess.SubprocessError) as error:
        summary["execution"]["driver_report"] = str(error)
    summary["settings"].update(cpu_threads=torch.get_num_threads(), cpu_interop_threads=torch.get_num_interop_threads())
    print(f"{gpu} | {device} | batch {BATCH} | expected {spec['count']} images", flush=True)
    if spec["kind"] == "oracle":
        from oracle import run_oracle
        run_oracle(run, summary, spec, data_dir, weight_dir, device, BATCH, WORKERS, setup_worker)
        return
    config = AutoConfig.from_pretrained(weight_dir, local_files_only=True)
    plant = spec["kind"] == "plant"
    if config.model_type != ("mobilenet_v2" if plant else "vit"):
        raise ValueError("Model architecture differs")
    if not plant and config.label2id != FACE_LABELS:
        raise ValueError("Unexpected real/fake model labels")
    rows = (load_plant(data_dir, config.label2id) if plant
            else load_faces(data_dir, spec, config.label2id))
    if len(rows) != spec["count"] or len({row[0] for row in rows}) != len(rows):
        raise ValueError("Complete test split count or unique sample coverage differs")
    processor = AutoImageProcessor.from_pretrained(weight_dir, local_files_only=True, use_fast=False)
    options = {} if plant else {"attn_implementation": "eager"}
    model, loading = AutoModelForImageClassification.from_pretrained(
        weight_dir, local_files_only=True, use_safetensors=not plant,
        output_loading_info=True, **options,
    )
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Checkpoint does not strictly match the model: {loading}")
    model = model.to(device=device, dtype=torch.float32).eval()
    loader = DataLoader(
        Images(data_dir, rows, plant), batch_size=BATCH, shuffle=False, num_workers=WORKERS,
        worker_init_fn=setup_worker, collate_fn=PreprocessBatch(processor),
    )
    predictions, annotations = [], []
    seconds = 0.0
    with torch.inference_mode(), (run / "run.log").open("a", encoding="utf-8") as log:
        for batch, (ids, labels, hashes, inputs) in enumerate(loader, 1):
            if tuple(inputs.shape[1:]) != (3, 224, 224):
                raise ValueError(f"Unexpected preprocessed shape: {inputs.shape}")
            pixels = inputs.to(device=device, dtype=torch.float32)
            if batch == 1:
                model(pixel_values=pixels)
            torch.musa.synchronize()
            start = time.perf_counter()
            logits = model(pixel_values=pixels).logits
            torch.musa.synchronize()
            seconds += time.perf_counter() - start
            if logits.shape != (len(ids), config.num_labels) or logits.device != device or logits.dtype != torch.float32:
                raise ValueError("Unexpected logits shape, device, or precision")
            logits = logits.cpu()
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite predictions")
            order = logits.argsort(descending=True, stable=True)[:, :min(config.num_labels, 5)]
            scores = logits.softmax(dim=1).gather(1, order).tolist()
            for sid, label, digest, ranked, probabilities in zip(ids, labels, hashes, order.tolist(), scores):
                expected_id, expected_label, _ = rows[len(predictions)]
                if (sid, label) != (expected_id, expected_label):
                    raise ValueError("Image processing order differs from the dataset manifest")
                annotations.append(dict(sample_id=sid, label=label, image_sha256=digest))
                predictions.append(dict(sample_id=sid, prediction=ranked[0], topk=ranked, scores=probabilities))
            if batch == 1 or batch % 20 == 0 or len(predictions) == len(rows):
                message = f"Progress {len(predictions)}/{len(rows)}"
                print(message, flush=True)
                print(message, file=log, flush=True)
    if len(predictions) != len(rows):
        raise ValueError("Incomplete prediction coverage")
    summary["timing"] = {
        "forward_seconds": seconds, "timed_images": len(rows),
        "measured_batches": batch, "forward_ms_per_image": seconds * 1000 / len(rows),
        "scope": "Synchronized MUSA forward; excludes one warmup, input transfer and postprocessing",
    }
    summary["evaluated_count"] = len(rows)
    bundle = "standardized_classification"
    publish(
        run / bundle,
        {"schema": "model-eval/classification-annotations/v1",
         "categories": [{"id": int(i), "name": n} for i, n in sorted(config.id2label.items())],
         "samples": annotations},
        predictions,
        {"model": {"model_id": spec["model_id"], "revision": spec["revision"]},
         "dataset": summary["dataset"], "timing": summary["timing"],
         "native_execution": [dict(summary["execution"], settings=summary["settings"])],
         "source": {"model_file_sha256": weight_hashes,
                    "inference_source_sha256": file_hash(Path(__file__))},
         "qualification": spec["split"],
         "limitations": [spec["limitation"]]},
    )
    write(run / "inference_output.json", {"state": "completed", "task": "classification", "bundles": [bundle]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=int(os.environ.get("OPPAIORACLE_DEVICE", "0")), help="MUSA device index")
    parser.add_argument("--data-dir", type=Path, help="Verified copy of the pinned data release")
    parser.add_argument("--weights-dir", type=Path, default=MODEL / "weights")
    parser.add_argument("--output-dir", type=Path, default=MODEL / "result/run_001")
    args = parser.parse_args()
    run = args.output_dir.absolute()
    if run.resolve() != run or run.parent != MODEL / "result":
        parser.error("--output-dir must be a new direct child of this model's result directory")
    spec = read(HELPERS / "spec.json")
    run.mkdir(exist_ok=False)
    summary = {"model_id": spec["model_id"], "revision": spec["revision"], "status": "running",
               "started_at": datetime.now(BEIJING).isoformat(), "command": sys.argv,
               "output_dir": str(run)}
    write(run / "summary.json", summary)
    try:
        snapshot = run / "source"
        snapshot.mkdir()
        for path in [Path(__file__), *sorted(HELPERS.iterdir())]:
            if path.is_file():
                shutil.copyfile(path, snapshot / path.name)
        evaluate(run, summary, spec, args.device, (args.data_dir or REPO / "dataset" / spec["dataset_dir"]).absolute(), args.weights_dir.absolute())
        summary["status"] = "completed"
    except BaseException as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        summary["finished_at"] = datetime.now(BEIJING).isoformat()
        write(run / "summary.json", summary)
    print(f"Completed | {summary['evaluated_count']} | {summary['timing']['forward_ms_per_image']:.4f} ms/image | {run}", flush=True)


if __name__ == "__main__":
    main()
