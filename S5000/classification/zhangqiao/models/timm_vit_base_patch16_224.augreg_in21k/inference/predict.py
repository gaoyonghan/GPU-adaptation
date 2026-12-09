#!/usr/bin/env python3
"""S5000 ViT AugReg 21K inference with MLU590-aligned native and restricted scoring."""

import argparse
import csv
import functools
import json
import os
import random
import socket
import sys
import time
import traceback
from pathlib import Path

MODEL_ROOT = Path(__file__).resolve().parents[1]
for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from classification import publish  # noqa: E402
from data_support import (  # noqa: E402
    ImageCollator,
    ImageDataset,
    build_samples,
    init_worker_threads,
    load_synsets,
    now,
    sha256,
)

MODEL_ID = "timm/vit_base_patch16_224.augreg_in21k"
WEIGHT_HASHES = {
    "config.json": "f6eff643617dc67341d73aad02452852d959cde3e33c18e5674e1f584df763e5",
    "model.safetensors": "2d31bb5597c720912f8ea5e4f1de73909a6911798d78ae5d1b9d63a955fed049",
}
DATASET = MODEL_ROOT.parents[3] / "dataset/imagenet-1k"


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def musa_device_index(value):
    """Parse a MUSA device given as N or musa:N."""
    index = value.removeprefix("musa:")
    if not index.isascii() or not index.isdecimal():
        raise argparse.ArgumentTypeError("Expected a device index or musa:N")
    return int(index)


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", "--dataset", type=Path, default=DATASET / "val")
    p.add_argument("--manifest", type=Path, default=DATASET / "hf_labels.csv")
    p.add_argument("--synsets", type=Path, default=DATASET / "imagenet1k_synsets.txt")
    p.add_argument("--model-dir", type=Path, default=MODEL_ROOT / "weights")
    p.add_argument("--device", type=musa_device_index, default=1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", "--max-images", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--output-dir",
        "--output-root",
        dest="output",
        type=Path,
        default=MODEL_ROOT / "result/run_001",
    )
    p.add_argument("--runtime", choices=("native",), default="native")
    p.add_argument("--phase", choices=("full", "smoke"))
    a = p.parse_args()
    if a.phase == "full" and a.limit is not None:
        p.error("--phase full cannot be combined with --limit")
    if a.phase == "smoke" and a.limit is None:
        a.limit = 32
    if a.batch_size != 32 or a.workers != 4 or a.device < 0:
        p.error("Require batch-size=32, workers=4, nonnegative device")
    if a.limit is not None and not 1 <= a.limit <= 50000:
        p.error("limit must be 1..50000")
    return a


def execute(a, out, result, log):
    import numpy
    import PIL
    import timm
    import torch
    import torch_musa
    from safetensors.torch import load_file
    from timm.data import ImageNetInfo, create_transform, resolve_model_data_config
    from torch.utils.data import DataLoader

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.musa.set_device(a.device)
    device = torch.device(f"musa:{a.device}")
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False
    for name, digest in WEIGHT_HASHES.items():
        if sha256(a.model_dir / name) != digest:
            raise ValueError("Uploaded weight/config changed: " + name)
    config = json.loads((a.model_dir / "config.json").read_text())
    if (
        config["architecture"] != "vit_base_patch16_224"
        or config["num_classes"] != 21843
    ):
        raise ValueError("Wrong ViT variant")
    synsets = load_synsets(a.synsets)
    indexed = build_samples(a.data_root.resolve(), synsets, a.manifest)
    from collections import Counter

    if len(indexed) != 50000 or Counter(t for _, t in indexed) != Counter(
        {i: 50 for i in range(1000)}
    ):
        raise ValueError(
            "Require ImageNet validation 50000 images, 1000 classes, 50 each"
        )
    if a.limit == 1000:
        first = {}
        for name, target in indexed:
            first.setdefault(target, (name, target))
        samples = [first[i] for i in range(1000)]
        method = "first manifest image per each of 1000 classes"
    elif a.limit is not None:
        chosen = sorted(random.Random(a.seed).sample(range(50000), a.limit))
        samples = [indexed[i] for i in chosen]
        method = "seeded random subset"
    else:
        samples = indexed
        method = "all 50000 validation images"
    native = ImageNetInfo("imagenet-21k-goog").label_names()
    if ImageNetInfo("imagenet-1k").label_names() != synsets:
        raise ValueError("Canonical ImageNet order changed")
    lookup = {name: i for i, name in enumerate(native)}
    if len(native) != len(lookup) != 21843 or len(native) != 21843:
        raise ValueError("Wrong native class list")
    mapped = [lookup.get(name) for name in synsets]
    missing = [name for name in synsets if name not in lookup]
    ids = [i for i, v in enumerate(mapped) if v is not None]
    if missing != ["n04399382"] or len(ids) != 999:
        raise ValueError("Unexpected unmapped categories")
    reference = json.loads((MODEL_ROOT / "inference/mlu590_reference.json").read_text())
    if reference["class_mapping"]["imagenet1k_id_to_model_id"] != mapped:
        raise ValueError("MLU590 native mapping differs")
    selected = [
        (name, target) for name, target in samples if mapped[target] is not None
    ]
    excluded = [
        dict(
            sample_id=name,
            imagenet1k_id=target,
            synset=synsets[target],
            reason="No native output class",
        )
        for name, target in samples
        if mapped[target] is None
    ]
    if not selected or (a.limit is None and len(selected) != 49950):
        raise ValueError("Wrong scoring coverage")
    mapping = dict(
        label_space="imagenet-21k-goog",
        native_synsets=native,
        imagenet1k_synsets=synsets,
        imagenet1k_id_to_model_id=mapped,
        restricted_imagenet1k_ids=ids,
        unmapped_synsets=missing,
        inferred_images=len(samples),
        scored_images=len(selected),
        excluded_images=excluded,
    )
    write(out / "class_mapping.json", mapping)
    with (out / "samples.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["sample_id", "imagenet1k_id", "synset", "native_id", "included_in_scoring"]
        )
        writer.writerows(
            (name, target, synsets[target], mapped[target], mapped[target] is not None)
            for name, target in samples
        )
    model = timm.create_model(
        config["architecture"],
        pretrained=False,
        num_classes=21843,
        global_pool=config["global_pool"],
        pretrained_cfg_overlay=config["pretrained_cfg"],
    )
    loading = model.load_state_dict(
        load_file(str(a.model_dir / "model.safetensors")), strict=True
    )
    data_cfg = resolve_model_data_config(model)
    expected = dict(
        input_size=[3, 224, 224],
        interpolation="bicubic",
        crop_pct=0.9,
        mean=[0.5] * 3,
        std=[0.5] * 3,
        crop_mode="center",
    )
    for key, value in expected.items():
        actual = (
            list(data_cfg[key])
            if isinstance(data_cfg[key], (tuple, list))
            else data_cfg[key]
        )
        if actual != value:
            raise ValueError("Unexpected preprocessing " + key)
    processor = create_transform(**data_cfg, is_training=False)
    model = model.eval().to(device=device, dtype=torch.float32)
    if (
        model.training
        or {p.dtype for p in model.parameters()} != {torch.float32}
        or {p.device for p in model.parameters()} != {device}
    ):
        raise RuntimeError("Model must be eval FP32 on requested GPU")
    dataset = ImageDataset(a.data_root.resolve(), samples)
    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4,
        drop_last=False,
        multiprocessing_context="spawn",
        collate_fn=ImageCollator(processor),
        worker_init_fn=functools.partial(init_worker_threads, output_dir=str(out)),
    )
    columns = torch.tensor([mapped[i] for i in ids], device=device, dtype=torch.long)
    settings = dict(
        batch_size=32,
        workers=4,
        cpu_threads=torch.get_num_threads(),
        cpu_interop_threads=torch.get_num_interop_threads(),
        dtype="float32",
        execution_mode="eager",
        warmup_batches=0,
        first_batch_included=True,
        matmul_allow_tf32=False,
        mudnn_allow_tf32=False,
        attention_fused_flags=sorted(
            {bool(x.fused_attn) for x in model.modules() if hasattr(x, "fused_attn")}
        ),
    )
    execution = dict(
        hostname=socket.gethostname(),
        pid=os.getpid(),
        python_executable=sys.executable,
        backend="musa",
        device=str(device),
        gpu_name=torch.musa.get_device_name(a.device),
        model_parameter_device=str(next(model.parameters()).device),
        model_parameter_dtype=str(next(model.parameters()).dtype),
    )
    result.update(
        model_id=MODEL_ID,
        weight_loading=dict(
            strict=True,
            missing_keys=loading.missing_keys,
            unexpected_keys=loading.unexpected_keys,
        ),
        model_file_sha256=WEIGHT_HASHES,
        settings=settings,
        execution=execution,
        preprocessing=dict(data_cfg, transform=str(processor)),
        environment=dict(
            torch=torch.__version__,
            torch_musa=torch_musa.__version__,
            timm=timm.__version__,
            numpy=numpy.__version__,
            pillow=PIL.__version__,
        ),
        selection=dict(
            method=method,
            seed=a.seed if method == "seeded random subset" else None,
            inferred_images=len(samples),
            scored_images=len(selected),
            excluded_images=len(excluded),
            missing_synsets=missing,
        ),
    )
    log(
        f"GPU {device}; input 224x224; 21843 native classes; infer {len(samples)}; score {len(selected)}; excluded {len(excluded)}"
    )
    predictions = {"global-21843": [], "restricted-999": []}
    seconds = 0.0
    count = 0
    batches = 0
    start = time.perf_counter()
    with (
        (out / "all_predictions.csv").open("x", newline="") as stream,
        torch.inference_mode(),
    ):
        writer = csv.writer(stream)
        writer.writerow(
            [
                "sample_id",
                "target_imagenet1k_id",
                "target_native_id",
                "scored",
                "native_top5",
                "native_scores",
                "restricted_top5",
                "restricted_scores",
            ]
        )
        for indices, pixels in loader:
            if tuple(pixels.shape[1:]) != (3, 224, 224):
                raise ValueError("Wrong input size")
            inputs = pixels.to(device=device, dtype=torch.float32)
            torch.musa.synchronize()
            t = time.perf_counter()
            logits = model(inputs)
            torch.musa.synchronize()
            seconds += time.perf_counter() - t
            if (
                logits.device != device
                or logits.dtype != torch.float32
                or logits.shape != (len(indices), 21843)
            ):
                raise RuntimeError("Wrong output")
            if not torch.isfinite(logits).all().item():
                raise RuntimeError("Nonfinite logits")
            if batches == 0:
                execution.update(
                    input_device=str(inputs.device),
                    output_device=str(logits.device),
                    first_input_shape=list(inputs.shape),
                    first_output_shape=list(logits.shape),
                )
            global_scores, global_rank = logits.topk(5, dim=1)
            restricted_scores, restricted_rank = logits.index_select(1, columns).topk(
                5, dim=1
            )
            for i, g, gs, r, rs in zip(
                indices,
                global_rank.cpu().tolist(),
                global_scores.cpu().tolist(),
                restricted_rank.cpu().tolist(),
                restricted_scores.cpu().tolist(),
            ):
                name, target = samples[i]
                r = [ids[j] for j in r]
                include = mapped[target] is not None
                writer.writerow(
                    [
                        name,
                        target,
                        mapped[target],
                        include,
                        json.dumps(g),
                        json.dumps(gs),
                        json.dumps(r),
                        json.dumps(rs),
                    ]
                )
                if include:
                    predictions["global-21843"].append(
                        dict(sample_id=name, prediction=g[0], topk=g, scores=gs)
                    )
                    predictions["restricted-999"].append(
                        dict(sample_id=name, prediction=r[0], topk=r, scores=rs)
                    )
            count += len(indices)
            batches += 1
            if batches % 100 == 0 or count == len(samples):
                log(
                    f"Progress {count}/{len(samples)}; elapsed={time.perf_counter() - start:.1f}s"
                )
    if count != len(samples):
        raise RuntimeError("Incomplete inference")
    records = [
        json.loads((out / "worker_threads" / f"worker_{i}.json").read_text())
        for i in range(4)
    ]
    if any((r["cpu_threads"], r["cpu_interop_threads"]) != (1, 1) for r in records):
        raise ValueError("Wrong worker settings")
    settings["worker_thread_records"] = records
    timing = dict(
        forward_seconds=seconds,
        timed_images=count,
        measured_batches=batches,
        mean_forward_ms_per_image=seconds * 1000 / count,
        unit="ms/image",
        scope="Synchronized full 21843-class model forward; includes all inferred images including excluded-class images and first batch; excludes decode, preprocessing, transfers, TopK, restricted-column selection and scoring; no extra warmup.",
    )
    write(out / "forward_timing.json", timing)
    result["timing"] = timing
    metadata = dict(
        model=dict(model_id=MODEL_ID),
        dataset=dict(
            id="imagenet-1k", split="validation", root=str(a.data_root.resolve())
        ),
        qualification="synset_mapped_validation_subset"
        if a.limit is None
        else "smoke_subset",
        limitations=[
            "n04399382 has no native output class and is excluded from scoring.",
            "Restricted-999 changes candidate space and is not a full ImageNet-1K 1000-class benchmark.",
        ],
        selection=result["selection"],
        preprocessing=data_cfg,
        native_execution=[dict(execution, settings=settings)],
        timing=timing,
        source=dict(
            model_file_sha256=WEIGHT_HASHES,
            inference_sha256=sha256(__file__),
            ground_truth_manifest=dict(path=str(a.manifest), sha256=sha256(a.manifest)),
            synsets_sha256=sha256(a.synsets),
            mapping_sha256=sha256(out / "class_mapping.json"),
            native_predictions_sha256=sha256(out / "all_predictions.csv"),
        ),
    )
    own = {}
    for folder in predictions:
        restricted = folder == "restricted-999"
        categories = (
            [dict(id=i, name=synsets[i]) for i in ids]
            if restricted
            else [dict(id=i, name=name) for i, name in enumerate(native)]
        )
        annotation = dict(
            schema="model-eval/classification-annotations/v1",
            categories=categories,
            samples=[
                dict(sample_id=name, label=target if restricted else mapped[target])
                for name, target in selected
            ],
        )
        rows = predictions[folder]
        if len(rows) != len(selected):
            raise ValueError("Incomplete scored predictions")
        bundle_meta = dict(
            metadata,
            conversion=dict(
                score_type="logits",
                ranking="native_saved_order",
                candidate_space=folder,
                restricted_candidates=restricted,
                mapping_sha256=sha256(out / "class_mapping.json"),
                dropped_samples=len(excluded),
            ),
        )
        publish(out / folder, annotation, rows, bundle_meta)
        truth = [x["label"] for x in annotation["samples"]]
        own[folder] = dict(
            images=len(rows),
            top1_accuracy_percent=100
            * sum(t == r["prediction"] for t, r in zip(truth, rows))
            / len(rows),
            top5_accuracy_percent=100
            * sum(t in r["topk"] for t, r in zip(truth, rows))
            / len(rows),
        )
    result.update(status="completed", native_metrics=own)
    write(
        out / "inference_output.json",
        dict(state="completed", task="classification", bundles=list(predictions)),
    )
    log("Completed " + json.dumps(dict(metrics=own, timing=timing)))


def main():
    a = args()
    out = a.output if a.output.is_absolute() else MODEL_ROOT / a.output
    out = out.resolve()
    if out == (MODEL_ROOT / "result").resolve() or not out.is_relative_to(
        (MODEL_ROOT / "result").resolve()
    ):
        raise ValueError("Output must be a run inside this model result/")
    out.mkdir(parents=True, exist_ok=False)
    (out / "evaluator_source.py").write_bytes(Path(__file__).read_bytes())
    result = dict(
        status="running",
        started_at=now(),
        arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
    )
    code = 0
    with (out / "run.log").open("x") as f:

        def log(message):
            text = f"[{now()}] {message}"
            print(text, flush=True)
            f.write(text + "\n")
            f.flush()

        try:
            execute(a, out, result, log)
        except BaseException as e:
            code = 1
            result.update(status="failed", error=f"{type(e).__name__}: {e}")
            log(traceback.format_exc())
        finally:
            result["finished_at"] = now()
            write(out / "summary.json", result)
    return code


if __name__ == "__main__":
    sys.exit(main())
