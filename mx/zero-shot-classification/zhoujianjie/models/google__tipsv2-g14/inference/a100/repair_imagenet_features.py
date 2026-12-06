"""Rebuild invalid TIPSv2 features and score the verified ImageNet 20-NN cache."""

from __future__ import annotations
from shared.dataset_paths import raw_dataset

import fcntl
import gc
import importlib.util
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = (Path(__file__).resolve().parents[4])
MODEL_DIR = Path(__file__).resolve().parents[2]
PRIOR = MODEL_DIR / "cache/imagenet1k_20nn"
WORK = Path(os.environ.get("A100_RUN_DIR", MODEL_DIR / "result/imagenet1k_20nn_repair")).resolve()
MODELS = ['google/tipsv2-g14']
import run_restored_top1_a100 as base
from run_tipsv2_restored_a100 import verify_split_metadata


def load_evaluator():
    source = base.scoped(MODEL_DIR / "inference/source/evaluate_imagenet_knn_official.py")
    spec = importlib.util.spec_from_file_location("tipsv2_evaluation", source)
    evaluator = importlib.util.module_from_spec(spec)
    from transformers import PreTrainedModel

    code = source.read_text()
    if isinstance(PreTrainedModel._fix_state_dict_key_on_load("layer_scale.gamma"), tuple):
        original = "staticmethod(lambda key: key)"
        if code.count(original) != 1:
            raise RuntimeError("The original LayerScale compatibility hook has changed")
        code = code.replace(original, "staticmethod(lambda key: (key, False))")
    exec(compile(code, str(source), "exec"), vars(evaluator))
    evaluator.ROOT = PRIOR
    evaluator.PREFLIGHT_PATH = WORK / "preflight.json"
    return evaluator


def preflight(ev, roots):
    original = ev.verify_split

    def verify_split(folder, split, expected_rows):
        return verify_split_metadata(ev, original, folder, split, expected_rows)

    ev.verify_split = verify_split
    report = ev.run_preflight(MODELS, roots["train"], roots["validation"], WORK)
    old = json.loads((MODEL_DIR / "result/a100_final_six/original_preflight.json").read_text())
    old_mappings = {entry["checkpoint"]: entry for entry in old["model_to_dataset_to_reference"]}
    for mapping in report["model_to_dataset_to_reference"]:
        if mapping != old_mappings[mapping["checkpoint"]]:
            raise ValueError(f"Historical evaluation protocol does not match {mapping['checkpoint']}")
    for split, dataset in report["dataset"].items():
        keys = ("name", "rows", "bytes")
        actual = [tuple(s[k] for k in keys) for s in dataset["shards"]]
        expected = [tuple(s[k] for k in keys) for s in old["dataset"][split]["shards"]]
        if actual != expected:
            raise ValueError(f"Historical {split} shard order or sizes differ")
    return report


def invalid_rows(features):
    squared_norm = np.einsum("ij,ij->i", features, features)
    return ~np.isfinite(squared_norm) | (np.abs(squared_norm - 1.0) > 1e-3)


def read_labels(path, expected_rows, num_classes):
    labels = np.fromfile(path, dtype="<i8")
    if len(labels) != expected_rows or np.any((labels < 0) | (labels >= num_classes)):
        raise ValueError(f"Invalid label cache: {path}")
    return labels


def repair_shard(ev, model_id, path, matching_labels, features, bad, model, transform, executor):
    batch_size = ev.MODEL_SPECS[model_id]["batch_size"]
    evaluated = 0
    elapsed = 0.0
    offset = 0
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=batch_size, columns=["image", "label"]):
        end = offset + batch.num_rows
        batch_labels = batch.column(1).to_numpy(zero_copy_only=False)
        if not np.array_equal(batch_labels, matching_labels[offset:end]):
            raise ValueError(f"Label or row order mismatch: {path.name} at row {offset}")
        batch_bad = bad[offset:end]
        if batch_bad.any():
            images = list(executor.map(
                ev.decode_and_transform_tips,
                batch.column(0).to_pylist(),
                (transform for _ in range(batch.num_rows)),
            ))
            started = time.perf_counter()
            regenerated = ev.encode_batch(model_id, model, transform, images)
            elapsed += time.perf_counter() - started
            if invalid_rows(regenerated).any():
                raise ValueError(f"Encoder produced invalid features: {path.name} at row {offset}")
            features[offset:end][batch_bad] = regenerated[batch_bad]
            evaluated += batch.num_rows
        offset = end
    if offset != len(features) or invalid_rows(features).any():
        raise ValueError(f"Invalid repaired feature rows in {path.name}")
    return evaluated, elapsed


def load_patch(ev, patch, expected, known_good, cached_features):
    receipt = json.loads(patch.with_suffix(".json").read_text())
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Repair manifest mismatch: {patch.name}")
    repaired = np.load(patch, allow_pickle=False)
    if repaired.shape != cached_features.shape or repaired.dtype != np.float32:
        raise ValueError(f"Unexpected patch shape or dtype: {patch.name}")
    if invalid_rows(repaired).any() or not np.array_equal(repaired[known_good], cached_features[known_good]):
        raise ValueError(f"Repair altered existing valid rows or contains invalid rows: {patch.name}")
    return repaired, receipt


def write_patch(ev, patch, features, receipt):
    temporary = patch.with_suffix(".part")
    with temporary.open("wb") as stream:
        np.save(stream, features, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(patch)
    ev.atomic_json(patch.with_suffix(".json"), {**receipt, })


def prepare_features(ev, report, model_id, split, data_root, out, model_context, executor):
    rows = ev.TRAIN_ROWS if split == "train" else ev.VAL_ROWS
    dim = ev.MODEL_SPECS[model_id]["dimension"]
    paths = ev.cache_paths(PRIOR / "features", model_id, split)
    progress = json.loads(paths["progress"].read_text())
    signature = ev.cache_signature(model_id, split, rows)
    if any(progress.get(key) != value for key, value in signature.items()):
        raise ValueError(f"Historical feature cache signature differs: {model_id} {split}")
    shards = report["dataset"][split]["shards"]
    if sorted(progress["completed_shards"]) != sorted(shard["name"] for shard in shards):
        raise ValueError(f"Historical cache shard list differs: {model_id} {split}")
    labels = read_labels(paths["labels"], rows, ev.NUM_CLASSES)
    if paths["features"].stat().st_size != rows * dim * 4:
        raise ValueError(f"Historical cache shape differs: {model_id} {split}")
    features = torch.empty((rows, dim), device="cuda", dtype=torch.float32)
    patch_dir = PRIOR / "repair_patches" / split
    patch_dir.mkdir(parents=True, exist_ok=True)
    repairs = []
    offset = 0
    with paths["features"].open("rb") as cache:
        for shard_index, shard in enumerate(shards, 1):
            count = shard["rows"]
            end = offset + count
            payload = cache.read(count * dim * 4)
            if len(payload) != count * dim * 4:
                raise ValueError(f"Short feature read: {model_id} {shard['name']}")
            cached = np.frombuffer(payload, dtype="<f4").reshape(count, dim).copy()
            bad = invalid_rows(cached)
            if bad.any():
                patch = patch_dir / Path(shard["name"]).with_suffix(".npy")
                expected = {
                    **signature, "shard": shard["name"], "start_row": offset, "shard_rows": count, "replaced_rows": int(bad.sum()),
                }
                if patch.is_file() and patch.with_suffix(".json").is_file():
                    cached, receipt = load_patch(ev, patch, expected, ~bad, cached)
                else:
                    path = base.scoped(data_root / "data" / shard["name"])
                    if "model" not in model_context:
                        print(f"LOAD {model_id}", flush=True)
                        model, transform, _ = ev.load_model(model_id)
                        model_context.update(model=model, transform=transform)
                    original_features = cached
                    repaired = cached.copy()
                    evaluated, elapsed = repair_shard(
                        ev, model_id, path, labels[offset:end], repaired, bad,
                        model_context["model"], model_context["transform"], executor,
                    )
                    write_patch(ev, patch, repaired, {
                        **expected, "encoded_rows": evaluated, "encoding_seconds": elapsed,
                    })
                    cached, receipt = load_patch(ev, patch, expected, ~bad, original_features)
                repairs.append(receipt)
                print(f"PATCH {model_id} {split} {shard['name']} "
                      f"rows={receipt['replaced_rows']} encoded={receipt['encoded_rows']}",
                      flush=True)
            features[offset:end].copy_(torch.from_numpy(cached))
            offset = end
            if shard_index % 25 == 0 or shard_index == len(shards):
                print(f"VALIDATED {model_id} {split} {shard_index}/{len(shards)} rows={offset}", flush=True)
    if offset != rows:
        raise ValueError(f"Number of validated rows differs: {model_id} {split}")
    return features, labels, repairs


def exact_knn(ev, model_id, train, train_labels, queries):
    # Same FP32 cosine search, top-k and weighted voting as the original evaluator.
    spec = ev.MODEL_SPECS[model_id]
    labels = torch.from_numpy(train_labels).cuda()
    predictions = []
    for offset in range(0, len(queries), 32):
        query = queries[offset:offset + 32]
        similarities = query @ train.T
        values, indices = similarities.topk(spec["neighbors"], dim=1, largest=True, sorted=True)
        neighbor_labels = labels[indices]
        weights = torch.softmax(values / spec["temperature"], dim=1)
        votes = torch.zeros((len(query), ev.NUM_CLASSES), dtype=torch.float32, device="cuda")
        votes.scatter_add_(1, neighbor_labels, weights)
        predictions.append(votes.argmax(dim=1).cpu().numpy())
        del similarities
        end = offset + len(query)
        if end % 8000 == 0 or end == len(queries):
            print(f"KNN {model_id} {end}/{len(queries)}", flush=True)
    return np.concatenate(predictions)


def run_model(ev, report, model_id, roots, executor):
    out = WORK
    out.mkdir(parents=True, exist_ok=True)
    summary = out / "summary.json"
    if summary.is_file() and json.loads(summary.read_text()).get("status") == "passed":
        print(f"SKIP previously repaired {model_id}", flush=True)
        return
    start = time.perf_counter()
    model_context = {}
    train, train_labels, train_patches = prepare_features(
        ev, report, model_id, "train", roots["train"], out, model_context, executor,
    )
    validation, val_labels, val_patches = prepare_features(
        ev, report, model_id, "validation", roots["validation"], out, model_context, executor,
    )
    model_context.clear()
    gc.collect()
    torch.cuda.empty_cache()
    started = time.perf_counter()
    predictions = exact_knn(ev, model_id, train, train_labels, validation)
    knn_elapsed = time.perf_counter() - started
    correct = int((predictions == val_labels).sum())
    patch_sets = {"train": train_patches, "validation": val_patches}
    result = {
        "status": "passed", "model_id": model_id,
        "model_to_dataset_to_reference": ev.mapping_for(model_id),
        "top1_percent": round(100.0 * correct / len(val_labels), 4),
        "correct": correct, "validation_rows": len(val_labels), "train_rows": len(train_labels),
        "validated_training_rows": len(train), "validated_validation_rows": len(validation),
        "replaced_feature_rows": {split: sum(p["replaced_rows"] for p in patches)
                                  for split, patches in patch_sets.items()},
        "encoded_images": {split: sum(p["encoded_rows"] for p in patches)
                           for split, patches in patch_sets.items()},
        "partial_encoding_seconds": sum(p["encoding_seconds"] for p in train_patches + val_patches),
        "knn_seconds": knn_elapsed, "repair_run_seconds": time.perf_counter() - start,
        "historical_features": str(PRIOR / "features" / model_id),
        "historical_summary": str(MODEL_DIR / "result/a100_final_six/original_summary.json"),
        "predictions": str(out / "top1_predictions.npy"),
        "patches": str(PRIOR / "repair_patches"),
        "finished_at": ev.now(),
        "full_model_inference_retimed": False,
    }
    write_patch(ev, out / "top1_predictions.npy", predictions, {"model_id": model_id})
    ev.atomic_json(summary, result)
    print(f"COMPLETE {model_id} {result['top1_percent']}% {correct}/{len(val_labels)}", flush=True)


def main():
    global np, pq, torch

    if Path.cwd().resolve() != ROOT:
        raise RuntimeError(f"Run from {ROOT}")
    base.scoped(WORK)
    WORK.mkdir(parents=True, exist_ok=True)
    lease = (WORK / "repair.lock").open("a")
    with lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        base.bootstrap()
        import numpy as np
        import pyarrow.parquet as pq
        import torch

        ev = load_evaluator()
        roots = {split: base.scoped(raw_dataset(f"imagenet1k_{split}"))
                 for split in ("train", "validation")}
        report = preflight(ev, roots)
        if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
            raise RuntimeError("Expected an A100 CUDA device")
        torch.backends.cuda.matmul.allow_tf32 = False
        failed = []
        with torch.inference_mode(), ThreadPoolExecutor(max_workers=8) as executor:
            for model_id in MODELS:
                print(f"START {model_id}", flush=True)
                try:
                    run_model(ev, report, model_id, roots, executor)
                except Exception:
                    traceback.print_exc()
                    failed.append(model_id)
                gc.collect()
                torch.cuda.empty_cache()
        ev.atomic_json(WORK / "queue_summary.json", {"failed_models": failed, "ended_at": ev.now()})
        return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
