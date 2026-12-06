#!/usr/bin/env python3
"""Run all 5,000 pinned Danbooru2022 image/tag pairs and score JoyTag on CUDA."""
import argparse
import functools
import importlib.metadata
import io
import math
import os
from pathlib import Path
import shutil
import socket
import sys
import time
from tempfile import TemporaryDirectory
import traceback
import zipfile
from datetime import datetime, timedelta, timezone

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"

MODEL_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_ROOT / "inference"))
from common import (ARCHIVE_HASH, COUNT, DATASET_REVISION, MODEL_ID, MODEL_REVISION,
                    REPO_ROOT, SCHEMA, SOURCE_COMMIT, TAG_COUNT, THRESHOLD,
                    WEIGHT_HASHES, file_hash, load_samples, read_json, require,
                    verify_inputs, write_json)

TZ = timezone(timedelta(hours=8))


def timestamp():
    return datetime.now(TZ).isoformat()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--model-dir", type=Path, default=MODEL_ROOT / "weights")
    parser.add_argument("--data-source", type=Path,
                        default=REPO_ROOT / "dataset/danbooru2022/data/data-0001.zip")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.device < 0:
        parser.error("Device number must be nonnegative")
    return args


class ZipImages:
    def __init__(self, archive_path, samples):
        self.archive_path = str(archive_path)
        self.samples = samples
        self.archive = None

    def __len__(self):
        return len(self.samples)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["archive"] = None
        return state

    def __getitem__(self, index):
        import numpy as np
        import torch
        from PIL import Image

        if self.archive is None:
            self.archive = zipfile.ZipFile(self.archive_path)
        entry = self.samples[index]["image_entry"]
        with Image.open(io.BytesIO(self.archive.read(entry))) as original:
            image = original.convert("RGB")
        side = max(image.size)
        padded = Image.new("RGB", (side, side), (255, 255, 255))
        padded.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
        image = padded.resize((448, 448), Image.Resampling.BICUBIC)
        pixels = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / np.float32(255)
        mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)[:, None, None]
        std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)[:, None, None]
        return index, torch.from_numpy(np.ascontiguousarray((pixels - mean) / std))


def init_worker(worker_id, output_dir):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    record = {"worker_id": worker_id, "pid": os.getpid(),
              "cpu_threads": torch.get_num_threads(),
              "cpu_interop_threads": torch.get_num_interop_threads()}
    write_json(Path(output_dir) / "worker_threads" / f"worker_{worker_id}.json", record)


def evaluate(args, run, summary, log):
    with TemporaryDirectory(prefix="wangxu-joytag-", dir="/tmp") as scratch:
        evaluate_local(args, run, summary, log, Path(scratch))


def evaluate_local(args, run, summary, log, scratch):
    import numpy as np
    import PIL
    import torch
    import torchvision
    import transformers
    from torch.utils.data import DataLoader

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(torch.cuda.is_available() and args.device < torch.cuda.device_count(),
            f"CUDA device {args.device} unavailable")
    torch.cuda.set_device(args.device)
    device = torch.device(f"cuda:{args.device}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    tags = verify_inputs(args.model_dir, args.data_source)
    samples = load_samples(args.data_source, tags)
    write_json(run / "samples.json", samples)
    write_json(run / "labels.json", tags)
    for filename in WEIGHT_HASHES:
        require(file_hash(args.model_dir / filename) == WEIGHT_HASHES[filename],
                f"Model input changed during preparation: {filename}")
    require((MODEL_ROOT / "inference/model_source.json").is_file(), "Missing source provenance")
    summary.update(
        model_id=MODEL_ID, model_revision=MODEL_REVISION, model_file_sha256=WEIGHT_HASHES,
        dataset={"id": "animelover/danbooru2022", "revision": DATASET_REVISION,
                 "scope": "all paired samples in data/data-0001.zip", "selected_count": COUNT,
                 "archive_sha256": ARCHIVE_HASH, "source": str(args.data_source.resolve()),
                 "source_tag_count": sum(row["source_tag_count"] for row in samples),
                 "unmapped_tag_count": sum(row["unmapped_tag_count"] for row in samples),
                 "samples_without_in_vocab_tags": sum(not row["labels"] for row in samples)},
        gpu={"device": str(device), "name": torch.cuda.get_device_name(args.device)},
        environment={"python": sys.version.split()[0], "python_executable": sys.executable,
                     "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                     "torchvision": torchvision.__version__, "transformers": transformers.__version__,
                     "numpy": np.__version__, "pillow": PIL.__version__,
                     "einops": importlib.metadata.version("einops")},
        settings={"dtype": "float32", "attention": "eager", "batch_size": 32, "workers": 4,
                  "warmup_batches": 1, "cpu_threads": torch.get_num_threads(),
                  "cpu_interop_threads": torch.get_num_interop_threads(), "amp_enabled": False,
                  "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                  "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32)},
        preprocessing={"input_shape": [3, 448, 448], "rgb": True,
                       "square_padding": "white, centered", "resize": "Pillow bicubic",
                       "mean": [0.48145466, 0.4578275, 0.40821073],
                       "std": [0.26862954, 0.26130258, 0.27577711]},
    )
    log(f"Validated {COUNT} image/tag pairs and {TAG_COUNT} model labels; {device}; FP32 eager.")
    from Models import VisionModel, eager_attention

    with torch.inference_mode():
        torch.manual_seed(42)
        query, key, value = [torch.randn(2, 3, 17, 16) for _ in range(3)]
        reference = torch.nn.functional.scaled_dot_product_attention(query, key, value)
        actual = eager_attention(query.to(device), key.to(device), value.to(device)).cpu()
        torch.testing.assert_close(actual, reference, atol=1e-4, rtol=1e-4)
        summary["attention_check"] = {"reference": "CPU PyTorch SDPA",
                                      "max_abs_error": float((actual - reference).abs().max())}
    model = VisionModel.load_model(args.model_dir).eval().to(device=device, dtype=torch.float32)
    require({p.device for p in model.parameters()} == {device}
            and {p.dtype for p in model.parameters()} == {torch.float32} and not model.training,
            "Model execution device, precision or eval mode differs")
    require(len(model.blocks) == 12 and model.image_size == 448 and model.n_tags == TAG_COUNT,
            "Loaded model architecture differs")
    dataset = ZipImages(args.data_source, samples)
    (run / "worker_threads").mkdir()
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4, drop_last=False,
                        multiprocessing_context="spawn", pin_memory=False,
                        worker_init_fn=functools.partial(init_worker, output_dir=str(run)))
    predictions = scratch / "predictions.npy"
    scores = np.lib.format.open_memmap(predictions, mode="w+", dtype=np.float32,
                                      shape=(COUNT, TAG_COUNT))
    forward_seconds, count, batches = 0.0, 0, 0
    with torch.inference_mode():
        probe = dataset[0][1].unsqueeze(0).to(device)
        probe_logits = model({"image": probe})["tags"]
        require(tuple(probe_logits.shape) == (1, TAG_COUNT)
                and torch.isfinite(probe_logits).all().item(), "Single-image model check failed")
        summary["single_image_check"] = {"sample_id": samples[0]["sample_id"],
                                         "output_shape": list(probe_logits.shape)}
        del probe, probe_logits
        warmup = torch.stack([dataset[i][1] for i in range(32)]).to(device)
        model({"image": warmup})
        torch.cuda.synchronize()
        del warmup
        log("Attention and single-image checks passed; warmup completed. Starting all 5,000 images.")
        for indices, pixels in loader:
            require(indices.tolist() == list(range(count, count + len(indices))), "Sample order differs")
            require(tuple(pixels.shape[1:]) == (3, 448, 448), "Input shape differs")
            pixels = pixels.to(device=device, dtype=torch.float32)
            torch.cuda.synchronize()
            started = time.perf_counter()
            logits = model({"image": pixels})["tags"]
            torch.cuda.synchronize()
            forward_seconds += time.perf_counter() - started
            require(logits.device == device and logits.dtype == torch.float32
                    and tuple(logits.shape) == (len(indices), TAG_COUNT), "Model output differs")
            require(torch.isfinite(logits).all().item(), "Nonfinite model logits")
            if batches == 0:
                summary["execution"] = {"input_device": str(pixels.device), "output_device": str(logits.device),
                                        "first_input_shape": list(pixels.shape),
                                        "first_output_shape": list(logits.shape)}
            probabilities = logits.cpu().sigmoid().numpy()
            require(np.isfinite(probabilities).all(), "Nonfinite predicted probabilities")
            scores[count:count + len(indices)] = probabilities
            count += len(indices)
            batches += 1
            summary["evaluated_count"] = count
            if batches % 10 == 0 or count == COUNT:
                scores.flush()
                log(f"Progress {count}/{COUNT}; forward={forward_seconds * 1000 / count:.4f} ms/image")
            del pixels, logits
    scores.flush()
    del scores
    shutil.copyfile(predictions, run / "predictions.npy")
    require(count == COUNT and batches == math.ceil(COUNT / 32), "Incomplete inference coverage")
    records = [read_json(run / "worker_threads" / f"worker_{i}.json") for i in range(4)]
    require(all(row["worker_id"] == i and row["cpu_threads"] == row["cpu_interop_threads"] == 1
                for i, row in enumerate(records)), "Worker thread settings differ")
    summary["settings"]["worker_thread_records"] = records
    summary["evaluated_count"] = count
    summary["timing"] = {"forward_seconds": forward_seconds, "forward_ms_per_image": 1000 * forward_seconds / count,
                         "timed_images": count, "measured_batches": batches,
                         "scope": "CUDA synchronized immediately before and after model forward; excludes warmup, input transfer, preprocessing, sigmoid, scoring and writes."}
    protocol = {"schema": SCHEMA, "scoring_ready": True, "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION, "dataset": summary["dataset"],
                "threshold": THRESHOLD, "threshold_operator": ">",
                "evaluation": {"tag_space": "all 5813 model tags", "unmarked_tags": "treated as negative",
                               "unmapped_source_tags": "excluded; counts recorded",
                               "micro": "all samples and all model tags",
                               "macro_f1_and_map": "model tags with at least one positive annotation",
                               "threshold_tuning": "none; fixed upstream example threshold",
                               "training_overlap": "not independently audited"},
                "artifact_sha256": {name: file_hash(run / name) for name in
                                    ("samples.json", "labels.json", "predictions.npy")}}
    write_json(run / "protocol.json", protocol)
    from evaluate_multilabel import evaluate as score_run

    metrics = score_run(run, predictions_path=predictions)
    summary["metrics"] = metrics["metrics"]
    summary["metric_scope"] = metrics["scope"]
    summary["status"] = "completed"
    write_json(run / "inference_output.json", {"state": "completed", "task": "multilabel_classification",
               "protocol": "protocol.json", "predictions": "predictions.npy", "metrics": "metrics.json"})
    log(f"Completed: mAP={metrics['metrics']['mAP']:.6f}; Micro-F1={metrics['metrics']['micro_f1']:.6f}; "
        f"Macro-F1={metrics['metrics']['macro_f1']:.6f}; mean_forward={1000 * forward_seconds / count:.4f} ms/image")


def main():
    args = parse_args()
    run = (args.output_dir or MODEL_ROOT / "result" /
           datetime.now(TZ).strftime("full_a100_%Y%m%d_%H%M%S_%f")).absolute()
    require(run.parent.resolve() == (MODEL_ROOT / "result").resolve(), "Output must be under this model's result/")
    require(not run.exists() and not run.is_symlink(), "Output directory already exists")
    run.mkdir(parents=True)
    snapshot = run / "source"
    snapshot.mkdir()
    shutil.copy2(__file__, snapshot / "inference.py")
    shutil.copytree(MODEL_ROOT / "inference", snapshot / "inference",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    summary = {"status": "running", "started_at": timestamp(), "model_id": MODEL_ID,
               "evaluated_count": 0, "host": socket.gethostname(), "pid": os.getpid(),
               "source_commit": SOURCE_COMMIT,
               "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}}
    code = 0
    with (run / "run.log").open("x", encoding="utf-8") as stream:
        def log(message):
            line = f"[{timestamp()}] {message}"
            print(line, flush=True)
            stream.write(line + "\n")
            stream.flush()
        log(f"Output directory: {run}")
        write_json(run / "summary.json", summary)
        try:
            evaluate(args, run, summary, log)
        except (Exception, KeyboardInterrupt) as exc:
            code = 1
            summary.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            log(traceback.format_exc())
        finally:
            summary["finished_at"] = timestamp()
            write_json(run / "summary.json", summary)
            log(f"Summary: {run / 'summary.json'}")
    return code


if __name__ == "__main__":
    sys.exit(main())
