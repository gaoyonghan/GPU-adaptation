"""Run the five archived FairFace classifiers through the Ultralytics PyTorch backend on MUSA."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import time
import traceback

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["YOLO_AUTOINSTALL"] = "false"

MODEL = Path(__file__).resolve().parent
REPO = MODEL.parents[3]
HELPERS = MODEL / "inference"
sys.path.insert(0, str(HELPERS))
from classification import file_hash, publish, read, write


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def check_weights():
    results = {}
    root = MODEL / "weights"
    for row in (root / "a100_weights.sha256").read_text(encoding="utf-8").splitlines():
        if not row or row.startswith("#"):
            continue
        digest, relative = row.split("  ", 1)
        path = root / relative
        if path.resolve(strict=True) != path or not path.is_relative_to(root) or file_hash(path) != digest:
            raise ValueError(f"The A100 weight SHA-256 differs: {relative}")
        results[relative] = digest
    return results


def inputs(spec):
    import pyarrow.parquet as pq

    frozen_index = HELPERS / "a100_index.jsonl"
    if file_hash(frozen_index) != spec["index_sha256"]:
        raise ValueError("A100 FairFace index checksum differs")
    rows = [json.loads(line) for line in frozen_index.read_text(encoding="utf-8").splitlines()]
    images = REPO / spec["data_path"]
    if images.resolve(strict=True) != images or images.stat().st_size != spec["data_size"]:
        raise ValueError("FairFace parquet path or container size differs")
    frozen_annotations = read(HELPERS / "a100_annotations.json")
    archived = [(row["sample_id"], row["label"]) for row in frozen_annotations["samples"]]
    if len(rows) != spec["samples"] or [(r["id"], r["target"]) for r in rows] != archived:
        raise ValueError("FairFace A100 labels conflict with the frozen source index")
    parquet = pq.ParquetFile(images)
    feature_names = json.loads(parquet.schema_arrow.metadata[b"huggingface"])["info"]["features"]["race"]["names"]
    expected_labels = [c["name"] for c in frozen_annotations["categories"]]
    covered = set()
    groups = [parquet.read_row_group(g, columns=["race"])["race"].to_pylist() for g in range(parquet.num_row_groups)]
    for row in rows:
        group, offset = row["group"], row["offset"]
        label = feature_names[groups[group][offset]]
        key = (group, offset)
        if (images.name, group, offset, label) != (row["id"].split(":")[0], int(row["id"].split(":")[1]),
                                                   int(row["id"].split(":")[2]), row["source_label"]):
            raise ValueError(f"FairFace source alignment differs: {row['id']}")
        if row["image_column"] != "image" or label != expected_labels[row["target"]] or key in covered:
            raise ValueError(f"FairFace annotation differs: {row['id']}")
        covered.add(key)
    if len(covered) != parquet.metadata.num_rows:
        raise ValueError("Incomplete FairFace validation coverage")
    return images, rows, frozen_annotations["categories"], file_hash(images)


class FairFace:
    def __init__(self, images, rows, transform):
        self.images = images
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import cv2
        import numpy as np
        from PIL import Image

        row = self.rows[index]
        payload = self.images[row["group"]][row["offset"]].as_py()["bytes"]
        decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError(f"OpenCV could not decode {row['id']}")
        pixels = self.transform(Image.fromarray(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)))
        return row["id"], row["target"], hashlib.sha256(payload).hexdigest(), pixels


def inference(spec, output, summary, device_index, smoke, variant_filter, log):
    import pyarrow.parquet as pq
    import torch
    import torch_musa
    from torch.utils.data import DataLoader
    from ultralytics import YOLO
    from ultralytics.data.augment import classify_transforms
    from ultralytics.nn.backends.pytorch import PyTorchBackend

    weight_hashes = check_weights()
    asset, indexed_rows, categories, asset_sha = inputs(spec)
    order_path = HELPERS / "a100_execution_order.json"
    if file_hash(order_path) != spec["orders_sha256"]:
        raise ValueError("The frozen A100 prediction order differs")
    orders = read(order_path)
    selected_count = 8 if smoke else len(indexed_rows)
    parquet = pq.ParquetFile(asset)
    image_groups = {group: parquet.read_row_group(group, columns=["image"], use_threads=False)["image"]
                    for group in range(parquet.num_row_groups)}
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.musa.set_device(device_index)
    device = torch.device(f"musa:{device_index}")
    gpu = torch.musa.get_device_name(device_index)
    if "S5000" not in gpu:
        raise RuntimeError(f"Expected an MTT S5000, got {gpu}")
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = True
    if hasattr(torch.backends.mudnn, "benchmark"):
        torch.backends.mudnn.benchmark = False
    transform = classify_transforms(size=224)
    execution = {"device": str(device), "gpu": gpu, "host": socket.gethostname(),
                 "python": sys.version.split()[0], "python_executable": sys.executable, "python_prefix": sys.prefix,
                 "versions": {dep: version(dep) for dep in
                              ("torch", "torch-musa", "torchvision", "ultralytics", "opencv-python", "numpy", "Pillow", "pyarrow")}}
    settings = {"dtype": "float32", "amp_enabled": False, "execution": "eager", "batch_size": 1, "workers": 2,
                "warmup_batches": 1, "archived_cli_warmup": 10, "image_size": 224,
                "cpu_threads": 1, "cpu_interop_threads": 1, "preprocess": str(transform),
                "matmul_allow_tf32": torch.backends.musa.matmul.allow_tf32,
                "mudnn_allow_tf32": torch.backends.mudnn.allow_tf32,
                "mudnn_benchmark": getattr(torch.backends.mudnn, "benchmark", None)}
    dataset = {"name": "FairFace 0.25 validation", "selected_count": selected_count,
               "parquet_sha256": asset_sha, "a100_index_sha256": spec["index_sha256"],
               "order": "Actual execution order captured by each variant's original A100 predictions"}
    summary.update(execution=execution, settings=settings, dataset=dataset, variants={})
    bundles = []
    exact_labels = [entry["name"] for entry in categories]
    normalize = lambda s: " ".join(s.lower().replace("_", " ").split())
    for name, baseline in spec["variants"].items():
        if variant_filter and name != variant_filter:
            continue
        positions = orders[name]["positions"]
        if sorted(positions) != list(range(len(indexed_rows))):
            raise ValueError(f"The A100 order does not cover the full variant: {name}")
        rows = [indexed_rows[index] for index in positions[:selected_count]]
        reference = orders[name]["top1"][:selected_count]
        checkpoint = MODEL / "weights" / spec["model_id"] / name
        relative = checkpoint.relative_to(MODEL / "weights").as_posix()
        if relative not in weight_hashes:
            raise ValueError(f"The checkpoint is not in the A100 checksum inventory: {name}")
        holder = YOLO(str(checkpoint), task="classify")
        backend = PyTorchBackend(holder.model, device=device, fp16=False, fuse=True, verbose=False)
        if [normalize(backend.names[i]) for i in range(len(exact_labels))] != list(map(normalize, exact_labels)):
            raise ValueError(f"YOLO label order differs for {name}")
        model = backend.model.eval()
        if any(p.device != device or p.dtype != torch.float32 for p in model.parameters()):
            raise ValueError("YOLO parameters must reside on the selected device in FP32")
        log(f"{name} | {device} | {len(rows)} images")
        data = FairFace(image_groups, rows, transform)
        loader = DataLoader(data, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)
        predictions, annotations = [], []
        forward_seconds = event_ms = 0.0
        start_event, end_event = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
        variant_root = output / "variants" / checkpoint.stem
        variant_root.mkdir(parents=True, exist_ok=False)
        with torch.inference_mode(), (variant_root / "samples.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_id", "label", "image_sha256"])
            backend.forward(torch.zeros((1, 3, 224, 224), device=device))
            torch.musa.synchronize(device_index)
            for step, (ids, labels, digests, pixels) in enumerate(loader, 1):
                pixels = pixels.to(device, non_blocking=True)
                torch.musa.synchronize(device_index)
                tick = time.perf_counter()
                start_event.record()
                result = backend.forward(pixels)
                end_event.record()
                torch.musa.synchronize(device_index)
                forward_seconds += time.perf_counter() - tick
                event_ms += start_event.elapsed_time(end_event)
                scores = result[0] if isinstance(result, (list, tuple)) else result
                if scores.device != device or scores.shape != (1, len(exact_labels)) or not torch.isfinite(scores).all().item():
                    raise ValueError("Invalid native YOLO probabilities")
                order = scores.argsort(dim=1, descending=True)[:, :5]
                ranks = order[0].tolist()
                ranked_scores = scores.gather(1, order)[0].tolist()
                sid, label, digest = ids[0], labels.item(), digests[0]
                if (sid, label) != (rows[step-1]["id"], rows[step-1]["target"]):
                    raise ValueError("YOLO sample order differs from the A100 traversal")
                predictions.append(dict(sample_id=sid, prediction=ranks[0], topk=ranks, scores=ranked_scores))
                annotations.append(dict(sample_id=sid, label=label, image_sha256=digest))
                writer.writerow([sid, label, digest])
                if step == 1 or step % 250 == 0 or step == len(rows):
                    summary["variants"][name] = {"completed_images": step, "expected_images": len(rows)}
                    write(output / "summary.json", summary)
                    log(f"{name} {step}/{len(rows)}")
        if len(predictions) != len(rows):
            raise ValueError("Incomplete YOLO prediction coverage")
        timing = {"timed_images": len(rows), "forward_seconds": forward_seconds,
                  "forward_ms_per_image": 1000 * forward_seconds / len(rows),
                  "musa_event_ms_per_image": event_ms / len(rows),
                  "scope": "MUSA synchronized native fused YOLO forward only"}
        agreement = sum(row["prediction"] == base for row, base in zip(predictions, reference, strict=True))
        bundle = variant_root / "standardized_classification"
        publish(bundle, {"schema": "model-eval/classification-annotations/v1",
                         "samples": annotations, "categories": categories}, predictions,
                {"model": {"model_id": spec["model_id"], "variant": name}, "dataset": dataset,
                 "timing": timing, "a100_baseline": baseline, "native_execution": [dict(execution, settings=settings)],
                 "a100_top1_prediction_matches": agreement,
                 "source": {"checkpoint_sha256": weight_hashes[relative]},
                 "qualification": "smoke" if smoke else "full_a100_eval_split"})
        bundles.append(bundle.relative_to(output).as_posix())
        summary["variants"][name] = {**timing, "a100_top1_prediction_matches": agreement}
        del model, backend, holder
    summary["evaluated_count"] = selected_count
    write(output / "inference_output.json", {"state": "completed", "task": "classification", "bundles": bundles})


def main():
    spec = read(HELPERS / "spec.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=4)
    parser.add_argument("--output-dir", type=Path,
                        help="New output directory; defaults to run_001 for the first full run")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--variant", choices=tuple(spec["variants"]))
    args = parser.parse_args()
    output = (args.output_dir or MODEL / "result/run_001").resolve()
    if args.output_dir is None and args.smoke:
        output = output.with_name(f"smoke_s5000_{time.time_ns()}_{os.getpid()}")
    if not output.is_relative_to(MODEL / "result") and not args.smoke:
        parser.error("--output-dir must be inside this model's result directory for formal runs")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        if args.output_dir is not None or args.smoke:
            raise
        output = output.with_name(f"full_s5000_{time.time_ns()}_{os.getpid()}")
        output.mkdir(parents=True, exist_ok=False)
    print(f"Output directory: {output}", flush=True)
    summary = {"status": "running", "model_id": spec["model_id"], "started_at": now(),
               "scope": "smoke" if args.smoke else "full"}
    write(output / "summary.json", summary)
    with (output / "run.log").open("w", encoding="utf-8", buffering=1) as stream:
        def log(value):
            line = f"[{now()}] {value}"
            print(line, flush=True)
            print(line, file=stream)

        try:
            shutil.copytree(HELPERS, output / "source", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copyfile(__file__, output / "source/inference.py")
            inference(spec, output, summary, args.device, args.smoke, args.variant, log)
        except Exception:
            summary.update(status="failed", finished_at=now())
            write(output / "summary.json", summary)
            log(traceback.format_exc())
            raise
        summary.update(status="completed", finished_at=now())
        write(output / "summary.json", summary)


if __name__ == "__main__":
    main()
