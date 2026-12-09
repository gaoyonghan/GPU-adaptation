"""Evaluate a pinned NSFW classifier on S5000 and emit the common scoring bundle."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import socket
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

MODEL = Path(__file__).resolve().parent
SHANGHAI = timezone(timedelta(hours=8))
BATCH_SIZE = 32
WORKERS = 4


def checked_path(path):
    path = Path(os.path.abspath(path))
    if path.resolve() != path:
        raise ValueError(f"路径含有软链接 {path}")
    return path


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
        return digest.hexdigest()


def verify_files(root, files, progress=None):
    for entry in files:
        path = checked_path(root / entry["path"])
        if not path.is_file() or path.stat().st_size != entry["size"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"缺失或校验失败 {path}")
        if progress:
            progress(f"校验通过 {path.name}")


def dataset_index(root, spec):
    import pyarrow.parquet as pq

    records = []
    for entry in spec["files"]:
        name = entry["path"]
        with pq.ParquetFile(root / name) as parquet:
            schema = parquet.schema_arrow
            if "image" not in schema.names or "bytes" not in {field.name for field in schema.field("image").type}:
                raise ValueError(f"Parquet 缺少内嵌图片列 {name}")
            if entry["label"] is None:
                features = json.loads(schema.metadata[b"huggingface"])["info"]["features"]
                if features["label"]["names"] != spec["source_labels"]:
                    raise ValueError(f"Parquet 类别顺序不匹配 {name}")
            shard_offset = 0
            for group in range(parquet.num_row_groups):
                row_count = parquet.metadata.row_group(group).num_rows
                labels = ([entry["label"]] * row_count if entry["label"] is not None
                          else parquet.read_row_group(group, columns=["label"])["label"].to_pylist())
                for offset, label in enumerate(labels):
                    sample_id = f"{name}:{shard_offset + offset:05d}"
                    if type(label) is not int or not 0 <= label < len(spec["labels"]):
                        raise ValueError(f"无效数据标签 {sample_id} {label!r}")
                    records.append((name, group, offset, sample_id, label))
                shard_offset += row_count
    counts = Counter(row[-1] for row in records)
    expected = dict(enumerate(spec["counts"]))
    if counts != expected:
        raise ValueError(f"标签样本数不匹配 {dict(counts)}，预期 {expected}")
    return records


class ParquetImages:
    def __init__(self, root, records):
        self.root = root
        self.records = records
        self.name = None
        self.group = None
        self.parquet = None
        self.images = None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import pyarrow.parquet as pq
        from PIL import Image

        name, group, offset, sample_id, _ = self.records[index]
        if name != self.name:
            if self.parquet is not None:
                self.parquet.close()
            self.parquet = pq.ParquetFile(self.root / name)
            self.name = name
            self.group = None
        if self.group != group:
            self.images = self.parquet.read_row_group(group, columns=["image"], use_threads=False)["image"]
            self.group = group
        try:
            raw = self.images[offset]["bytes"].as_py()
            with Image.open(io.BytesIO(raw)) as image:
                rgb = image.convert("RGB")
            return index, rgb, hashlib.sha256(raw).hexdigest()
        except Exception as error:
            raise ValueError(f"无法解码图片 {sample_id}") from error


class Collator:
    def __init__(self, transform, backend):
        self.transform = transform
        self.backend = backend

    def __call__(self, batch):
        import torch

        indices, images, digests = zip(*batch)
        if self.backend == "timm":
            inputs = torch.stack([self.transform(image) for image in images])
        else:
            inputs = self.transform(images=list(images), return_tensors="pt")["pixel_values"]
        return indices, inputs, digests


def init_worker(worker_id):
    import torch

    torch.set_num_threads(1)
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise RuntimeError(f"DataLoader worker {worker_id} 线程设置不匹配")


def load_model(spec, weights):
    config = json.loads((weights / "config.json").read_bytes())
    if spec["backend"] == "timm":
        import timm
        from safetensors.torch import load_file
        from timm.data import create_transform, resolve_data_config
        from timm.layers import set_fused_attn

        if (config["architecture"] != "vit_tiny_patch16_384" or config["label_names"] != spec["native_labels"]
                or config["num_classes"] != len(spec["native_labels"])):
            raise ValueError("Marqo 配置与锁定的架构或类别顺序不符")
        set_fused_attn(False)
        model = timm.create_model(config["architecture"], pretrained=False,
                                  num_classes=config["num_classes"], global_pool=config["global_pool"])
        model.load_state_dict(load_file(weights / "model.safetensors"), strict=True)
        if any(getattr(module, "fused_attn", False) for module in model.modules()):
            raise ValueError("timm 模型仍启用了 fused attention")
        preprocessing = resolve_data_config({}, pretrained_cfg=config["pretrained_cfg"], model=model)
        transform = create_transform(**preprocessing, is_training=False)
        return model, transform, preprocessing, {"timm": timm.__version__}

    import transformers
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    labels = {str(i): label for i, label in enumerate(spec["native_labels"])}
    if config["model_type"] != "vit" or config["id2label"] != labels:
        raise ValueError("ViT 配置与锁定的类别顺序不符")
    processor = AutoImageProcessor.from_pretrained(weights, local_files_only=True, use_fast=False)
    model, loading = AutoModelForImageClassification.from_pretrained(
        weights, local_files_only=True, use_safetensors=True, attn_implementation="eager", output_loading_info=True)
    if any(loading.values()) or model.config._attn_implementation != "eager":
        raise ValueError(f"ViT 权重载入或注意力配置异常 {loading}")
    return model, processor, processor.to_dict(), {"transformers": transformers.__version__}


def evaluate(args, spec, output, summary, log):
    import numpy as np
    import PIL
    import pyarrow
    import safetensors
    import torch
    import torch_musa
    from torch.utils.data import DataLoader

    weights = checked_path(MODEL / "weights")
    data = spec["dataset"]
    source = checked_path(MODEL.parents[3] / "dataset" / data["directory"])
    weights_manifest = checked_path(weights / "model_files.sha256").read_text(encoding="utf-8")
    hashes = {row["path"]: row["sha256"] for row in spec["files"]}
    declared = {name: digest for digest, name in (line.split() for line in weights_manifest.splitlines()
                                                 if line and not line.startswith("#"))}
    if declared != hashes or f"# Revision: {spec['revision']}" not in weights_manifest.splitlines():
        raise ValueError("权重清单与锁定版本不符")
    verify_files(weights, spec["files"], log)
    verify_files(source, data["files"], log)
    records = dataset_index(source, data)
    log(f"共 {len(records):,} 张，类别样本数 {data['counts']}")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.musa.is_available() or not 0 <= args.device < torch.musa.device_count():
        raise ValueError(f"MUSA 设备不可用 musa:{args.device}")
    device = torch.device(f"musa:{args.device}")
    torch.musa.set_device(device)
    gpu = torch.musa.get_device_name(args.device)
    if "S5000" not in gpu.upper():
        raise ValueError(f"设备不是 S5000 {gpu}")
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False
    model, transform, preprocessing, model_environment = load_model(spec, weights)
    model = model.to(device=device, dtype=torch.float32).eval()
    forward = model if spec["backend"] == "timm" else lambda inputs: model(pixel_values=inputs).logits
    native_to_target = spec["native_to_target"]
    classes = data["labels"]
    size = spec["image_size"]
    if sorted(native_to_target) != list(range(len(classes))):
        raise ValueError("类别映射不是一一对应")

    images = ParquetImages(source, records)
    loader = DataLoader(images, batch_size=BATCH_SIZE, shuffle=False, num_workers=WORKERS,
                        worker_init_fn=init_worker, collate_fn=Collator(transform, spec["backend"]))
    summary.update(
        dataset=dict(id=data["id"], revision=data["revision"], directory=f"dataset/{data['directory']}",
                     qualification=data["qualification"], selected_count=len(records),
                     class_counts=dict(zip(classes, data["counts"])),
                     files=[{k: v for k, v in entry.items() if k != "label"} for entry in data["files"]]),
        model_files_sha256=hashes,
        weight_revision=spec["revision"],
        settings=dict(dtype="float32", attention="eager", batch_size=BATCH_SIZE, workers=WORKERS,
                      warmup_batches=1, cpu_threads=torch.get_num_threads(),
                      cpu_interop_threads=torch.get_num_interop_threads(), amp_enabled=False,
                      matmul_allow_tf32=bool(torch.backends.musa.matmul.allow_tf32),
                      mudnn_allow_tf32=bool(torch.backends.mudnn.allow_tf32)),
        execution=dict(device=str(device), gpu=gpu, hostname=socket.gethostname(), pid=os.getpid(),
                       python_executable=sys.executable),
        environment=dict(python=platform.python_version(), torch=torch.__version__,
                         torch_musa=torch_musa.__version__, pillow=PIL.__version__, numpy=np.__version__,
                         pyarrow=pyarrow.__version__, safetensors=safetensors.__version__, **model_environment),
        preprocessing=preprocessing,
        class_mapping=[dict(native_id=i, native_label=label, category_id=native_to_target[i])
                       for i, label in enumerate(spec["native_labels"])],
        limitations=data["limitations"],
    )
    predictions = []
    forward_seconds = 0.0
    measured_batches = 0
    log(f"{gpu} | {device} | FP32, eager, batch={BATCH_SIZE}, workers={WORKERS}, input={size}×{size}")
    with (output / "predictions.csv").open("x", encoding="utf-8", newline="") as prediction_file, \
            (output / "samples.csv").open("x", encoding="utf-8", newline="") as sample_file, \
            torch.inference_mode(), torch.autocast(device_type="musa", enabled=False):
        pred_writer, sample_writer = csv.writer(prediction_file), csv.writer(sample_file)
        pred_writer.writerow(["sample_id", "target_id", "predicted_id", "ranked_category_ids",
                              "ranked_probabilities"])
        sample_writer.writerow(["sample_id", "label", "image_sha256"])
        for indices, pixels, digests in loader:
            if tuple(pixels.shape) != (len(indices), 3, size, size) or pixels.dtype != torch.float32:
                raise ValueError(f"输入形状或精度不匹配 {pixels.shape} {pixels.dtype}")
            pixels = pixels.to(device=device, dtype=torch.float32)
            if measured_batches == 0:
                probe = forward(pixels)
                torch.musa.synchronize()
                if tuple(probe.shape) != (BATCH_SIZE, len(classes)) or not torch.isfinite(probe).all().item():
                    raise ValueError("预热批输出检查失败")
                del probe
                log("一批 32 张预热通过，开始正式计时")
            torch.musa.synchronize()
            start = time.perf_counter()
            logits = forward(pixels)
            torch.musa.synchronize()
            forward_seconds += time.perf_counter() - start
            if tuple(logits.shape) != (len(indices), len(classes)) or logits.dtype != torch.float32 or logits.device != device:
                raise ValueError("模型输出设备、维度或精度不匹配")
            logits = logits.cpu()
            if not torch.isfinite(logits).all().item():
                raise ValueError("模型输出含非有限数值")
            native_ranks = logits.argsort(dim=1, descending=True, stable=True).tolist()
            probabilities = logits.softmax(dim=1).tolist()
            for i, digest, native_rank, probability in zip(indices, digests, native_ranks, probabilities):
                if i != len(predictions):
                    raise ValueError("DataLoader 样本顺序不匹配")
                _, _, _, sample_id, target = records[i]
                ranks = [native_to_target[j] for j in native_rank]
                scores = [probability[j] for j in native_rank]
                predictions.append(dict(sample_id=sample_id, prediction=ranks[0], topk=ranks, scores=scores))
                sample_writer.writerow([sample_id, target, digest])
                pred_writer.writerow([sample_id, target, ranks[0], json.dumps(ranks), json.dumps(scores)])
            measured_batches += 1
            summary["evaluated_count"] = len(predictions)
            if measured_batches % 10 == 0 or len(predictions) == len(records):
                log(f"Progress {len(predictions)}/{len(records)}")
                sample_file.flush()
                prediction_file.flush()

    if len(predictions) != len(records) or measured_batches != math.ceil(len(records) / BATCH_SIZE):
        raise ValueError("样本覆盖或正式计时批数不匹配")
    summary["timing"] = dict(forward_seconds=forward_seconds, timed_images=len(records), measured_batches=measured_batches,
                             forward_ms_per_image=1000 * forward_seconds / len(records),
                             forward_scope="MUSA synchronized before and after forward; warmup excluded.")
    samples = [dict(sample_id=row[-2], label=row[-1]) for row in records]
    summary["top1_accuracy_percent"] = 100 * sum(p["prediction"] == s["label"]
                                                 for p, s in zip(predictions, samples)) / len(samples)
    annotation = dict(schema="model-eval/classification-annotations/v1",
                      categories=[dict(id=i, name=name) for i, name in enumerate(classes)], samples=samples)
    sys.path.insert(0, str(MODEL / "inference"))
    from classification import publish, write

    metadata = dict(
        model=dict(model_id=spec["model_id"], revision=spec["revision"]), dataset=summary["dataset"],
        native_execution=[dict(summary["execution"], settings=summary["settings"])],
        timing=summary["timing"], qualification=data["qualification"], limitations=data["limitations"],
        source=dict(model_file_sha256=hashes, inference_source_sha256=sha256(output / "inference_source.py"),
                    samples_sha256=sha256(output / "samples.csv"), predictions_sha256=sha256(output / "predictions.csv")),
        conversion=dict(class_mapping=summary["class_mapping"], dropped_samples=0),
    )
    log("正在写入标准评分包")
    publish(output / "standardized_classification", annotation, predictions, metadata)
    write(output / "inference_output.json",
          dict(state="completed", task="classification", bundles=["standardized_classification"]))
    summary["status"] = "completed"
    log(f"Completed: Top-1={summary['top1_accuracy_percent']:.4f}%; "
        f"mean_forward={summary['timing']['forward_ms_per_image']:.4f} ms/image")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.device < 0:
        parser.error("--device 需要非负整数")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    spec_path = checked_path(MODEL / "inference/specification.json")
    spec = json.loads(spec_path.read_bytes())
    stamp = datetime.now(SHANGHAI).strftime("full_s5000_%Y%m%d_%H%M%S_%f")
    results = checked_path(MODEL / "result")
    output = checked_path(args.output_dir or results / stamp)
    if output.parent != results:
        parser.error("--output-dir 必须指向当前模型 result/ 下的一个新运行目录")
    output.mkdir(exist_ok=False)
    for name, path in {"inference_source.py": Path(__file__),
                       "classification_source.py": MODEL / "inference/classification.py",
                       "specification.json": spec_path,
                       "public_evaluator_source.py": MODEL.parents[3] / "classification/evaluate.py"}.items():
        (output / name).write_bytes(checked_path(path).read_bytes())

    summary = dict(status="running", model_id=spec["model_id"], evaluated_count=0,
                   started_at=datetime.now(SHANGHAI).isoformat())
    with (output / "run.log").open("x", encoding="utf-8") as stream:
        def log(message):
            line = f"[{datetime.now(SHANGHAI).isoformat()}] {message}"
            print(line, flush=True)
            print(line, file=stream, flush=True)

        log(f"Output directory: {output}")
        try:
            evaluate(args, spec, output, summary, log)
        except (Exception, KeyboardInterrupt):
            summary.update(status="failed", error=traceback.format_exc())
            log(summary["error"])
        finally:
            summary["finished_at"] = datetime.now(SHANGHAI).isoformat()
            (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            log(f"Summary: {output / 'summary.json'}")
    return 0 if summary["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
