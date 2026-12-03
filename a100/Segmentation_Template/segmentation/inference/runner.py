"""调度数据读取、模型加载、预热、预测缓存及运行环境记录。"""

import importlib.metadata
import os
import platform
import random
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .bundle import json_metadata
from .components.registry import create_adapter
from .dataset import (
    METRICS,
    PREDICTION_CACHE_SCHEMA,
    CacheWriter,
    load_dataset,
    make_request,
    write_json,
)


def seed_all(seed):
    """设置 Python、NumPy 以及已加载的 PyTorch 的随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    if "torch" in sys.modules:
        sys.modules["torch"].manual_seed(seed)


def configure_runtime(requested, threads):
    """设置 PyTorch 线程数，解析运行设备并检查 CUDA 可用性。"""
    import torch

    torch.set_num_threads(threads)
    available = torch.cuda.is_available()
    device = ("cuda" if available else "cpu") if requested == "auto" else requested
    cuda = device == "cuda" or (device.startswith("cuda:") and device[5:].isdigit())
    if device != "cpu" and not cuda:
        raise ValueError("Use cpu, cuda, cuda:N or auto.")
    if cuda and not available:
        raise ValueError("CUDA is unavailable in the selected runtime.")
    if cuda and ":" in device:
        torch.cuda.set_device(device)
    return device


def run_inference(model, args, result, config):
    """运行单个模型的完整推理阶段并生成可供评测导出的预测缓存。"""
    request, effective = make_request(model, config, args)
    cache = result / "prediction_cache"
    started = time.perf_counter()
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        + "_"
        + uuid.uuid4().hex[:6]
    )
    seed_all(request["seed"])
    device = configure_runtime(request["device"], args.threads)
    if device == "cpu" and request["precision"] != "fp32":
        raise ValueError("CPU requires fp32; specify --precision fp32")
    seed_all(request["seed"])
    dataset = load_dataset(
        Path(request["dataset_root"]),
        request["dataset"],
        request["split"],
        effective,
    )
    count = min(len(dataset), args.limit) if args.limit else len(dataset)
    effective.update(
        model_id=model.name,
        dataset_name=request["dataset"],
        categories=dataset.categories,
    )
    weight_root = (model / "weights" / config["weight_path"]).resolve()
    if not weight_root.exists():
        raise FileNotFoundError(
            f"Model weights are missing at {weight_root}. "
            "Place the local checkpoint at that path or update weight_path in "
            f"{model / 'weights' / 'model.json'}."
        )
    begin = time.perf_counter()
    adapter = create_adapter(effective, weight_root, device, request["precision"])
    with ExitStack() as resources:
        if callable(getattr(adapter, "close", None)):
            resources.callback(adapter.close)
        model_load = time.perf_counter() - begin
        begin = time.perf_counter()
        first = dataset.load(0)
        data_seconds = time.perf_counter() - begin
        begin = time.perf_counter()
        for _ in range(args.warmup):
            adapter.predict(first)
            _pipeline_synchronize(device)
        warmup_seconds = time.perf_counter() - begin
        # 预热完成后重新开始前向计时，首个样本仍计入正式预测。
        if hasattr(adapter, "reset_forward_timing"):
            adapter.reset_forward_timing()
        seed_all(request["seed"])
        dataset_info = dict(
            name=request["dataset"],
            splits=dataset.splits,
            scope="subset" if count < len(dataset) else "full",
            count=count,
            full_count=len(dataset),
            categories=dataset.categories,
            task=dataset.task,
            ap_supported=dataset.ap_supported,
            ap_reason=dataset.ap_reason,
            manifest_status=dataset.manifest.get("status"),
        )
        cache.mkdir(parents=True, exist_ok=False)
        writer = CacheWriter(cache, args.shard_mib * 1024 * 1024)
        (
            shards,
            forwards,
            pipelines,
            data_seconds,
            cache_seconds,
            prediction_metadata,
        ) = predict_to_cache(
            model.name, adapter, device, dataset, count, first, writer, data_seconds
        )
        timing = timing_summary(forwards, pipelines, count)
        if hasattr(adapter, "forward_timing_metadata"):
            timing.update(adapter.forward_timing_metadata(count))
        timing.update(
            warmup_samples=args.warmup,
            warmup_seconds=warmup_seconds,
            model_load_seconds=model_load,
            data_loading_seconds=data_seconds,
            prediction_cache_seconds=cache_seconds,
            batch_size_source_samples=1,
            inference_and_cache_seconds=time.perf_counter() - started,
        )
        environment = capture_environment(
            device, request["precision"], prediction_metadata
        )
        if hasattr(adapter, "forward_execution_metadata"):
            environment["backend_execution"] = adapter.forward_execution_metadata()
        manifest = dict(
            schema_version=PREDICTION_CACHE_SCHEMA,
            status="complete",
            model_id=model.name,
            run_id=run_id,
            request=request,
            config=effective,
            dataset=dataset_info,
            environment=environment,
            timing=timing,
            shards=shards,
        )
        write_inference_results(result, cache, manifest)
        print(f"CACHED {model.name}: {count} samples -> {cache}", flush=True)


def predict_to_cache(
    model_name,
    adapter,
    device,
    dataset,
    sample_count,
    first,
    writer,
    first_load_seconds,
):
    """按数据集顺序逐样本推理，分别统计读取、推理流水线和缓存写入时间。"""
    pipelines, forwards = [], []
    load_seconds = first_load_seconds
    pipeline_seconds = write_seconds = 0.0
    with writer:
        for index in range(sample_count):
            begin = time.perf_counter()
            sample = first if index == 0 else dataset.load(index)
            load_seconds += time.perf_counter() - begin
            # 同步设备，避免异步 CUDA 调用让计时提前结束。
            _pipeline_synchronize(device)
            begin = time.perf_counter()
            prediction = adapter.predict(sample)
            _pipeline_synchronize(device)
            elapsed = time.perf_counter() - begin
            pipelines.append(elapsed)
            pipeline_seconds += elapsed
            forwards.append(prediction.forward_seconds)
            begin = time.perf_counter()
            writer.add(
                {
                    "index": index,
                    "sample_id": sample.sample_id,
                    "pipeline_seconds": pipelines[-1],
                    "prediction": {
                        "semantic": prediction.semantic,
                        "instances": prediction.instances,
                        "forward_seconds": prediction.forward_seconds,
                        "metadata": prediction.metadata,
                    },
                }
            )
            write_seconds += time.perf_counter() - begin
            if index == 0 or (index + 1) % 25 == 0 or index + 1 == sample_count:
                print(
                    f"[{model_name}] inferred {index + 1}/{sample_count}; "
                    f"pipeline={pipeline_seconds:.1f}s data={load_seconds:.1f}s "
                    f"cache={write_seconds:.1f}s",
                    flush=True,
                )
        begin = time.perf_counter()
        shards = writer.finish()
        write_seconds += time.perf_counter() - begin
    return shards, forwards, pipelines, load_seconds, write_seconds, prediction.metadata


def write_inference_results(result, cache, manifest):
    """写入环境与计时摘要，并在分片写完后发布完整的缓存清单。"""
    environment, timing = manifest["environment"], manifest["timing"]
    write_json(result / "environment.json", environment)
    write_json(result / "timing.json", timing)
    write_json(
        result / "results.json",
        {
            "status": "cached",
            "model_id": manifest["model_id"],
            "run_id": manifest["run_id"],
            "prediction_cache": "prediction_cache",
            "request": manifest["request"],
            "scope": manifest["dataset"]["scope"],
            "metrics": dict.fromkeys(METRICS),
            "timing": timing,
            "environment": environment,
        },
    )
    write_json(cache / "manifest.json", manifest)


def timing_summary(forward, pipeline, sample_count):
    """汇总前向和推理流水线的总耗时、每样本均值及覆盖范围。"""
    valid = len(forward) == sample_count and all(
        (x is not None and np.isfinite(x) and (x >= 0) for x in forward)
    )
    total = float(sum(forward)) if valid else None
    return {
        "sample_count": sample_count,
        "total_forward_seconds": total,
        "mean_forward_ms": 1000 * total / sample_count
        if total is not None and sample_count
        else None,
        "total_pipeline_seconds": float(sum(pipeline)),
        "mean_pipeline_ms": 1000 * sum(pipeline) / sample_count
        if sample_count
        else None,
        "forward_timed_sample_count": sum((x is not None for x in forward)),
        "forward_time_reason": None
        if valid
        else "Backend did not expose isolated forward timing for every sample.",
        "pipeline_scope": "preprocessing + synchronized inference + postprocessing; excludes data loading and export",
    }


def capture_environment(device, precision, prediction_metadata):
    """采集 Python、依赖库、系统、GPU 和适配器执行信息供结果复现。"""
    packages = {}
    for name in [
        "numpy",
        "Pillow",
        "pycocotools",
        "torch",
        "torchvision",
        "transformers",
        "onnxruntime",
        "onnxruntime-gpu",
    ]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    try:
        gpu = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        nvidia = {
            "available": gpu.returncode == 0,
            "output": (gpu.stdout + gpu.stderr).strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        nvidia = {"available": False, "output": str(exc)}
    result = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": packages,
        "requested_device": device,
        "precision": precision,
        "nvidia_smi": nvidia,
        "environment_overrides": {
            k: os.environ[k]
            for k in (
                "CUDA_VISIBLE_DEVICES",
                "LD_PRELOAD",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "MPLCONFIGDIR",
                "HF_MODULES_CACHE",
            )
            if k in os.environ
        },
    }
    torch = sys.modules.get("torch")
    if torch is not None:
        result["torch_cuda_version"] = torch.version.cuda
        result["torch_cuda_available"] = torch.cuda.is_available()
        result["torch_num_threads"] = torch.get_num_threads()
        if torch.cuda.is_available():
            result["gpu_name"] = torch.cuda.get_device_name(
                device if str(device).startswith("cuda") else None
            )
    result["actual_device"] = device
    result["adapter_execution"] = {
        key: json_metadata(prediction_metadata[key])
        for key in (
            "actual_precision",
            "precision",
            "providers",
            "runtime",
            "backend",
            "timing_scope",
            "forward_scope",
        )
        if key in prediction_metadata
    }
    return result


def _pipeline_synchronize(device):
    """等待 CUDA 上的流水线操作完成，以取得准确的端到端耗时。"""
    torch = sys.modules.get("torch")
    if (
        str(device).startswith("cuda")
        and torch is not None
        and torch.cuda.is_available()
    ):
        torch.cuda.synchronize(device)
