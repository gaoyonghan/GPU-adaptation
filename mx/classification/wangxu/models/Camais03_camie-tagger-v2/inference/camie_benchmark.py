#!/usr/bin/env python3
"""Run the complete pinned 5000-image Danbooru2022 shard on A100."""

import argparse
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
import time
from tempfile import TemporaryDirectory
from datetime import datetime, timedelta, timezone

from camie_danbooru2022 import ARCHIVE_HASH, DATASET_REVISION, COUNT, sha256, load_samples, ZipImages

SHANGHAI = timezone(timedelta(hours=8))
BATCH_SIZE = 32
WORKERS = 4
LABELS = 70527
RATINGS = dict(g="general", s="sensitive", q="questionable", e="explicit")


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)



def verify_weights(root, spec):
    if any((root / name).is_symlink() for name in spec["files"]):
        raise ValueError("Weights must be direct files")
    hashes = {name: sha256(root / name) for name in spec["files"]}
    if hashes != spec["files"]:
        raise ValueError("Downloaded Camie file hashes differ from the pinned release")
    return hashes


def eager_flash(q, k, v, *, dropout_p, softmax_scale, causal):
    if dropout_p != 0 or causal:
        raise ValueError("Unexpected v1 attention mode")
    return ((q @ k.transpose(-1, -2)) * softmax_scale).softmax(dim=-1) @ v


def read_metadata(root, spec):
    metadata = json.loads((root / spec["metadata"]).read_text(encoding="utf-8"))
    mapping = metadata if spec["version"] == 1 else metadata["dataset_info"]["tag_mapping"]
    names = [mapping["idx_to_tag"][str(index)] for index in range(LABELS)]
    if len(set(names)) != LABELS or set(names) != set(mapping["tag_to_category"]):
        raise ValueError("Invalid Camie label vocabulary")
    return metadata, mapping, names


def load_model(root, spec, metadata, mapping):
    import torch
    from safetensors.torch import load_file

    source = root / spec["source"]
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader("camie_upstream", loader=None))
    code = source.read_text(encoding="utf-8")
    if spec["version"] == 2:
        # Pinned upstream file ends with an incomplete, unused predict declaration.
        unfinished = "\n    def predict"
        if code.rstrip().endswith(unfinished):
            code = code.rstrip()[:-len(unfinished)] + "\n"
        import timm

        timm.layers.set_fused_attn(False)
        torch.backends.mha.set_fastpath_enabled(False)
        code = code.replace("pretrained=True,", "pretrained=False,")
        code = code.replace(", torch.autocast('cuda', dtype=torch.bfloat16)", "")
    else:
        module.flash_attn_func = eager_flash
    exec(compile(code, str(source), "exec"), module.__dict__)
    if spec["version"] == 2:
        info = metadata["model_info"]
        model = module.ImageTagger(LABELS, None, model_name=info["backbone"],
                                   num_heads=info["num_attention_heads"], dropout=0,
                                   pretrained=False, tag_context_size=info["tag_context_size"],
                                   use_gradient_checkpointing=False, img_size=info["img_size"])
        model._flags["model_stats"] = False
    else:
        info = json.loads((root / "model_info_refined.json").read_text(encoding="utf-8"))
        tags = module.TagDataset(LABELS, {int(k): v for k, v in mapping["idx_to_tag"].items()},
                                 mapping["tag_to_category"])
        model = module.ImageTagger(LABELS, tags, model_name=info["backbone"],
                                   num_heads=info["num_heads"], dropout=0, pretrained=False,
                                   tag_context_size=info["tag_context_size"])
    model.load_state_dict(load_file(root / spec["checkpoint"]), strict=True)
    return model.eval()


class Images:
    def __init__(self, paths, version):
        self.paths = paths
        self.version = version

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        import hashlib
        from PIL import Image
        from torchvision.transforms.functional import normalize, to_tensor

        path = self.paths[index]
        payload = path.read_bytes()
        if hashlib.md5(payload).hexdigest() != path.stem:
            raise ValueError(f"Original image checksum differs: {path.name}")
        with Image.open(io.BytesIO(payload)) as original:
            image = original.convert("RGB")
        width, height = image.size
        if width > height:
            size = (512, max(1, int(512 / (width / height))))
        else:
            size = (max(1, int(512 * (width / height))), 512)
        image = image.resize(size, Image.Resampling.LANCZOS)
        color = (0, 0, 0) if self.version == 1 else (124, 116, 104)
        canvas = Image.new("RGB", (512, 512), color)
        canvas.paste(image, ((512 - size[0]) // 2, (512 - size[1]) // 2))
        tensor = to_tensor(canvas)
        if self.version == 2:
            tensor = normalize(tensor, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        return tensor


def initialize_worker(_):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def forward(model, version, pixels):
    outputs = model(pixels)
    return outputs[1] if version == 1 else outputs["refined_predictions"]


def score_logits(logits, samples, label_count):
    import numpy as np
    from sklearn.metrics import average_precision_score

    positives = [[] for _ in range(label_count)]
    for i, sample in enumerate(samples):
        for tag in sample["labels"]:
            positives[tag].append(i)
    tp_total = fp_total = fn_total = 0
    ap_sum = f1_sum = 0.0
    supported = 0
    # Keep the score file row-major for inference writes. Score each label tile in memory.
    for start in range(0, label_count, 256):
        end = min(start + 256, label_count)
        scores = np.ascontiguousarray(logits[:, start:end].T)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite prediction")
        predicted = scores >= 0.0
        predicted_counts = predicted.sum(axis=1)
        for offset, sample_indices in enumerate(positives[start:end]):
            predicted_count = int(predicted_counts[offset])
            if not sample_indices:
                fp_total += predicted_count
                continue
            tp = int(predicted[offset, sample_indices].sum())
            weight = len(sample_indices)
            truth = np.zeros(len(samples), dtype=np.uint8)
            truth[sample_indices] = 1
            ap_sum += float(average_precision_score(truth, scores[offset]))
            f1_sum += 2 * tp / (predicted_count + weight)
            tp_total += tp
            fp_total += predicted_count - tp
            fn_total += weight - tp
            supported += 1
        if start % 4096 == 0 or end == label_count:
            print(f"Scoring labels {end}/{label_count}; positive-support labels scored={supported}", flush=True)
    return {
        "mAP": ap_sum / supported, "macro_f1": f1_sum / supported,
        "micro_f1": 2 * tp_total / (2 * tp_total + fp_total + fn_total),
    }, supported


def score_run(output, logits_path=None):
    import numpy as np

    bundle = output / "standardized_multilabel"
    annotations = json.loads((bundle / "annotations.json").read_text(encoding="utf-8"))
    names = annotations["labels"]
    samples = annotations["samples"]
    logits = np.load(logits_path or bundle / "logits.npy", mmap_mode="r", allow_pickle=False)
    if len(samples) != COUNT or len(names) != LABELS or logits.shape != (len(samples), len(names)):
        raise ValueError("Unexpected prediction or annotation dimensions")
    metrics, supported = score_logits(logits, samples, len(names))
    expected_supported = len({label for row in samples for label in row["labels"]})
    if supported != expected_supported or supported == 0:
        raise ValueError(f"Positive-label coverage differs: {supported}")
    result = {
        "state": "completed", "scope": {"images": len(samples), "output_labels": len(names),
                                         "labels_with_positive_support": supported},
        "probability_threshold": 0.5, "threshold_rule": ">=",
        "ap_and_macro_f1_scope": "Labels with a positive ground-truth example",
        "micro_f1_scope": "All output labels, including labels without a positive example",
        **metrics,
    }
    write_json(bundle / "metrics.json", result)
    return result


def infer(folder, spec, output, gpu_index):
    with TemporaryDirectory(prefix="wangxu-camie-", dir="/tmp") as scratch:
        return infer_local(folder, spec, output, gpu_index, Path(scratch))


def infer_local(folder, spec, output, gpu_index, scratch):
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    data = folder.parents[3] / "dataset/danbooru2022/data/data-0001.zip"
    weights = folder / "weights"
    if data.resolve(strict=True) != data or weights.resolve(strict=True) != weights:
        raise ValueError("Dataset and weights must use direct paths")
    if sha256(data) != ARCHIVE_HASH:
        raise ValueError("Pinned Danbooru2022 shard checksum differs")
    hashes = verify_weights(weights, spec)
    metadata, mapping, names = read_metadata(weights, spec)
    samples, annotation_scope = load_samples(data, names)
    ground_truth = [row["labels"] for row in samples]
    needed = len(samples) * len(names) * 4 + 100 * 1024**2
    if shutil.disk_usage(scratch).free < needed:
        raise OSError(f"Insufficient disk space; require {needed / 1024**3:.2f} GiB")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available() or not 0 <= gpu_index < torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {gpu_index} is unavailable")
    torch.cuda.set_device(gpu_index)
    device = torch.device(f"cuda:{gpu_index}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_model(weights, spec, metadata, mapping).to(device=device, dtype=torch.float32)
    dataset = ZipImages(data, samples, spec["version"])
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=WORKERS,
                        multiprocessing_context="spawn", worker_init_fn=initialize_worker)
    print(f"{spec['id']}: {len(dataset)} images on {torch.cuda.get_device_name(gpu_index)} ({device})", flush=True)
    summary = {
        "status": "running", "model_id": spec["id"], "revision": spec["revision"],
        "dataset": {"id": "animelover/danbooru2022", "revision": DATASET_REVISION,
                    "source": str(data), "archive_sha256": ARCHIVE_HASH, "selected_count": COUNT,
                    "scope": "all 5000 image/tag pairs in data/data-0001.zip; same sample IDs as JoyTag",
                    "qualification": "Danbooru2022 fixed-shard cross-dataset evaluation; training overlap not independently verified",
                    "annotation_scope": annotation_scope},
        "weights_sha256": hashes, "started_at": now(),
        "settings": {"device": str(device), "gpu": torch.cuda.get_device_name(gpu_index),
                     "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                     "attention": "eager", "dtype": "float32", "batch_size": BATCH_SIZE,
                     "workers": WORKERS, "warmup_batches": 1, "cpu_threads": 1, "cpu_interop_threads": 1,
                     "amp_enabled": False, "matmul_allow_tf32": False, "cudnn_allow_tf32": False},
    }
    output.mkdir(exist_ok=False)
    bundle = output / "standardized_multilabel"
    bundle.mkdir()
    write_json(output / "summary.json", summary)
    try:
        evidence = output / "source"
        evidence.mkdir()
        for source in (folder / "inference.py", Path(__file__), Path(__file__).with_name("camie_danbooru2022.py"),
                       Path(__file__).with_name("benchmark_spec.py"), weights / spec["source"]):
            shutil.copyfile(source, evidence / source.name)
        write_json(output / "tag_mapping_report.json", annotation_scope)
        write_json(output / "samples.json", samples)
        write_json(bundle / "annotations.json", {"schema": "camie-multilabel/v1", "labels": names,
                   "samples": [{"sample_id": row["sample_id"], "labels": tags}
                               for row, tags in zip(samples, ground_truth, strict=True)]})
        tmp_logits = scratch / "logits.npy"
        logits = np.lib.format.open_memmap(tmp_logits, mode="w+", dtype=np.float32,
                                          shape=(len(dataset), LABELS))
        seconds = 0.0
        count = 0
        with torch.inference_mode():
            one = dataset[0].unsqueeze(0).to(device=device, dtype=torch.float32)
            probe = forward(model, spec["version"], one)
            torch.cuda.synchronize()
            check_output(probe, 1, torch, device)
            del one, probe
            for batch_number, pixels in enumerate(loader, 1):
                pixels = pixels.to(device=device, dtype=torch.float32)
                if batch_number == 1:
                    warmup = forward(model, spec["version"], pixels)
                    torch.cuda.synchronize()
                    check_output(warmup, len(pixels), torch, device)
                    del warmup
                torch.cuda.synchronize()
                started = time.perf_counter()
                output_tensor = forward(model, spec["version"], pixels)
                torch.cuda.synchronize()
                seconds += time.perf_counter() - started
                if (output_tensor.dtype != torch.float32 or output_tensor.device != device
                        or output_tensor.shape != (len(pixels), LABELS)):
                    raise RuntimeError("Unexpected Camie output shape, device or dtype")
                values = output_tensor.cpu().numpy()
                if not np.isfinite(values).all():
                    raise RuntimeError("Non-finite Camie prediction")
                logits[count:count + len(values)] = values
                count += len(values)
                if batch_number == 1 or batch_number % 20 == 0 or count == len(dataset):
                    print(f"{count}/{len(dataset)}", flush=True)
        if count != len(dataset):
            raise ValueError("Cannot score an incomplete run")
        logits.flush()
        del logits
        summary["evaluated_count"] = count
        summary["timing"] = {"forward_seconds": seconds, "forward_ms_per_image": 1000 * seconds / count,
                             "measured_batches": batch_number, "timed_images": count,
                             "scope": "CUDA synchronized forward only; one warmup batch excluded"}
        summary["metrics"] = score_run(output, logits_path=tmp_logits)
        published = bundle / "logits.partial.npy"
        shutil.copyfile(tmp_logits, published)
        published.replace(bundle / "logits.npy")
        write_json(output / "inference_output.json", {"state": "completed", "task": "multilabel_classification",
                   "bundles": ["standardized_multilabel"]})
        summary["status"] = "completed"
    except BaseException as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        summary["finished_at"] = now()
        write_json(output / "summary.json", summary)
    for key, label in (("mAP", "mAP"), ("micro_f1", "Micro-F1"), ("macro_f1", "Macro-F1")):
        print(f"{label}: {summary['metrics'][key]:.4%}")
    print(f"平均前向: {summary['timing']['forward_ms_per_image']:.4f} ms/张\n结果目录: {output}")


def now():
    return datetime.now(SHANGHAI).isoformat()


def check_output(output, count, torch, device):
    if (output.shape != (count, LABELS) or output.dtype != torch.float32
            or output.device != device or not torch.isfinite(output).all().item()):
        raise RuntimeError(f"Invalid untimed probe output for {count} images")


def main(folder, spec):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = folder / "result"
    output = args.output_dir or root / datetime.now(SHANGHAI).strftime("full_a100_%Y%m%d_%H%M%S_%f")
    output = output.resolve()
    if not output.is_relative_to(root) or output == root:
        parser.error("--output-dir must be inside the model result directory")
    infer(folder, spec, output, args.device)
