from imagenet_input import frozen_directory_index
#!/usr/bin/env python3
"""Eight frozen classification protocols; no implicit weight/data downloads at inference."""
import argparse
import collections
import contextlib
import csv
import fcntl
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import traceback
import zipfile

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "models.json").read_text())
RUNTIME = (HERE / ".runtime").resolve()


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".writing-")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextlib.contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def check_environment():
    versions = {name: importlib.metadata.version(name) for name in MANIFEST["versions"]}
    return versions






def check_model(spec):
    root = Path(MANIFEST["model_root"]) / spec["model_id"]
    for name, expected in spec["files"].items():
        path = root / name
        if not path.is_file() or path.stat().st_size != expected["size"] or digest(path) != expected["sha256"]:
            raise RuntimeError(f"Missing/changed frozen model asset: {path}")
    return root


def normal_label(label):
    return " ".join(label.replace("_", " ").split())


def dataset_sources(kind):
    root = Path(MANIFEST["dataset_root"])
    return {"imagenet": [Path(MANIFEST["imagenet_zip"])],
            "plantvillage": [root / "plantvillage_eval/data.zip", root / "plantvillage_eval/splits/color_test.txt"],
            "synthraise": [root / "synthbuster_eval/synthbuster.zip", root / "raise_tiff_x300_kaggle/raise_tiff_x300_kaggle.zip"]}[kind]


def prepare_dataset(kind):
    """Use MX's frozen sample order and labels; only relocate data paths."""
    model = HERE.parents[1]
    config = json.loads((model / 'paths.json').read_text())
    dataset = Path(os.environ.get('MODEL_DATASET_ROOT', config['dataset_root']))
    if not dataset.is_absolute(): dataset = model / dataset
    dataset = dataset.resolve()
    names = {'imagenet': 'imagenet1k_val', 'plantvillage': 'plantvillage_index', 'synthraise': 'synthraise_index'}
    cache = dataset / 'prepared' / names[kind]
    result = json.loads((cache / 'index.json').read_text())
    sources = dataset_sources(kind)
    identity = [{'path': str(p), 'size': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns} for p in sources]
    if kind == 'plantvillage': identity[-1]['sha256'] = result['sources'][-1]['sha256']
    if kind != 'synthraise' or len(sources) != len(result['sources']):
        raise ValueError('Expected the frozen Synthbuster and RAISE sources')
    for got, old in zip(identity, result['sources']):
        if Path(got['path']).name != Path(old['path']).name or got['size'] != old['size']:
            raise ValueError(f'Frozen archive differs: {got["path"]}')
    archive_paths = {old['path']: str(new) for old, new in zip(result['sources'], sources)}
    for row in result['rows']:
        if 'archive' in row: row['archive'] = archive_paths[row['archive']]
        if kind == 'imagenet':
            old = Path(row['path'])
            row['path'] = str(cache / 'val' / old.parent.name / old.name)
    from contextlib import ExitStack
    with ExitStack() as stack:
        archives = {str(path): stack.enter_context(zipfile.ZipFile(path)) for path in sources}
        for row in result['rows']:
            if archives[row['archive']].getinfo(row['member']).CRC != row['crc32']:
                raise ValueError(f'Frozen sample CRC changed: {row["id"]}')
    result['sources'] = identity
    if kind == 'imagenet': result['folder'] = str(cache)
    result.pop('fingerprint', None)
    result['fingerprint'] = canonical(result)
    return result


def select_rows(data, limit):
    rows = data['rows']
    if not limit:
        return rows
    representatives = {}
    for row in rows:
        representatives.setdefault(row['group'], row['id'])
    chosen = set(list(representatives.values())[:limit])
    for row in rows:
        if len(chosen) == limit:
            break
        chosen.add(row['id'])
    return [row for row in rows if row['id'] in chosen]


def read_image(row, archives):
    from PIL import Image
    if "path" in row:
        with Image.open(row["path"]) as image:
            return image.convert("RGB")
    path = row["archive"]
    if path not in archives:
        archives[path] = zipfile.ZipFile(path)
    with archives[path].open(row["member"]) as handle, Image.open(handle) as image:
        return image.convert("RGB")


def label_mapping(spec, data, model_root):
    config = json.loads((model_root / "config.json").read_text())
    if spec["runner"] != "hf":
        return list(range(len(data["classes"])))
    labels = [config["id2label"][str(i)] for i in range(len(config["id2label"]))]
    if spec["dataset"] == "imagenet":
        # HF canonical lemmas must match the author-supplied ImageNet output order exactly.
        if labels != data["label_descriptions"]:
            raise RuntimeError("HF ImageNet labels differ from canonical index order; explicit mapping required")
        return list(range(1000))
    targets = [normal_label(x) for x in labels]
    source = [normal_label(x) for x in data["classes"]]
    assert len(set(targets)) == len(targets) and set(source) == set(targets)
    return [targets.index(x) for x in source]


def read_records(path):
    if not path.exists():
        return []
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def configure_npu(device):
    import torch
    import torch_npu
    if not device.startswith('npu:') or not device[4:].isdigit() or not torch.npu.is_available():
        raise ValueError('An available Ascend npu:x device is required')
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False


def hf_inference(spec, data, model_root, output, limit, device, mapping):
    configure_npu(device)
    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    processor = AutoImageProcessor.from_pretrained(model_root, local_files_only=True, use_fast=False)
    model, loading = AutoModelForImageClassification.from_pretrained(model_root, local_files_only=True, output_loading_info=True)
    if loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("error_msgs"):
        raise RuntimeError(f"Incomplete model load: {loading}")
    model.to(device).eval()
    selected = select_rows(data, limit)
    predictions = output / "predictions.jsonl"
    records = read_records(predictions)
    by_id = {r["id"]: r for r in records}
    if len(by_id) != len(records) or not set(by_id) <= {r["id"] for r in selected}:
        raise RuntimeError("Duplicate/out-of-split resume records")
    pending = [r for r in selected if r["id"] not in by_id]
    archives = {}
    forward_seconds = 0.0
    torch.npu.synchronize(device)
    started = time.perf_counter()
    torch.npu.reset_peak_memory_stats(device)
    try:
        with predictions.open("a") as handle:
            for start in range(0, len(pending), spec["batch_size"]):
                batch = pending[start:start + spec["batch_size"]]
                images = [read_image(row, archives) for row in batch]
                inputs = processor(images=images, return_tensors="pt").to(device)
                with torch.inference_mode():
                    torch.npu.synchronize(device)
                    forward_start = time.perf_counter()
                    logits = model(**inputs).logits.float()
                    torch.npu.synchronize(device)
                    forward_seconds += time.perf_counter() - forward_start
                assert logits.shape == (len(batch), len(mapping)) and torch.isfinite(logits).all()
                top = logits.topk(min(5, logits.shape[1]), dim=1).indices.cpu().tolist()
                probabilities = logits.softmax(-1).cpu().tolist() if spec["dataset"] == "synthraise" else None
                for index, row in enumerate(batch):
                    record = {"id": row["id"], "target": mapping[row["label"]], "prediction": top[index][0], "top5": top[index]}
                    if probabilities:
                        record.update(group=row["group"], p_artificial=probabilities[index][0])
                    handle.write(json.dumps(record, allow_nan=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                completed = len(records) + start + len(batch)
                if start == 0 or completed % 200 < spec["batch_size"] or completed == len(selected):
                    print(f"[{spec['sequence']}] {completed}/{len(selected)}", flush=True)
    finally:
        for archive in archives.values():
            archive.close()
    records = read_records(predictions)
    assert len(records) == len(selected) and {r["id"] for r in records} == {r["id"] for r in selected}
    save(output / 'timing.json', {'timed_images': len(pending), 'forward_seconds': forward_seconds,
         'inference_e2e_seconds': time.perf_counter() - started,
         'peak_allocated_bytes': torch.npu.max_memory_allocated(device),
         'forward_method': 'synchronized NPU perf_counter'})
    return records


class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)
    def flush(self):
        for stream in self.streams:
            stream.flush()




def classification_metrics(records, spec):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
    y = [r["target"] for r in records]
    predicted = [r["prediction"] for r in records]
    result = {"top1_percent": 100 * accuracy_score(y, predicted),
              "macro_f1": f1_score(y, predicted, average="macro", zero_division=0)}
    if spec["dataset"] == "imagenet":
        result["top5_percent"] = 100 * accuracy_score([True] * len(y), [r["target"] in r["top5"] for r in records])
    else:
        result["confusion_matrix"] = confusion_matrix(y, predicted, labels=list(range(38 if spec["dataset"] == "plantvillage" else 2))).tolist()
    if spec["dataset"] == "synthraise":
        result["auroc_artificial_positive"] = roc_auc_score([int(v == 0) for v in y], [r["p_artificial"] for r in records])
        groups = sorted({r["group"] for r in records} - {"real"})
        per_group = {}
        for group in groups:
            rows = [r for r in records if r["group"] in (group, "real")]
            assert len(rows) == 600
            per_group[group] = {"images": len(rows), "accuracy_percent": 100 * accuracy_score([r["target"] for r in rows], [r["prediction"] for r in rows]),
                                "auroc": roc_auc_score([int(r["target"] == 0) for r in rows], [r["p_artificial"] for r in rows])}
        result["per_generator_balanced"] = per_group
        result["generator_macro_accuracy_percent"] = sum(v["accuracy_percent"] for v in per_group.values()) / 9
    return result


def run(spec, args):
    output = args.output_root / spec["model_key"]
    with locked(output / ".lock"):
        status_path = output / "status.json"
        old = json.loads(status_path.read_text()) if status_path.exists() else None
        status = {"state": "preflight_ready", "sequence": spec["sequence"], "model_id": spec["model_id"], "manifest_snapshot": spec}
        started = time.time()
        try:
            versions = check_environment()
            model_root = check_model(spec)
            data = prepare_dataset(spec["dataset"])
            mapping = label_mapping(spec, data, model_root)
            from classification_capture import snapshot_gt
            snapshot_gt(output, select_rows(data, args.max_images), mapping)
            fingerprint = canonical({"spec": spec, "versions": versions, "dataset": data["fingerprint"], "mapping": mapping,
                                     "runner_sha256": digest(__file__), "device": args.device})
            if old and old.get("run_fingerprint") and old["run_fingerprint"] != fingerprint:
                raise RuntimeError("Frozen protocol changed; use a NEW OUTPUT_ROOT. Old results were not overwritten.")
            if old and (old["state"] == "complete" or old["state"] == "partial_complete" and old.get("requested_images") == args.max_images):
                if old["state"] == "complete":
                    saved_metrics = json.loads((output / "metrics.json").read_text())
                    assert saved_metrics["run_fingerprint"] == fingerprint and saved_metrics["evaluation_images"] == len(data["rows"])
                if spec["runner"] == "hf":
                    saved_records = read_records(output / "predictions.jsonl")
                    expected_rows = select_rows(data, old["requested_images"])
                    assert len(saved_records) == len(expected_rows) and {r["id"] for r in saved_records} == {r["id"] for r in expected_rows}
                print(f"[{spec['sequence']}] 已完成当前范围，跳过", flush=True)
                return True
            status.update(run_fingerprint=fingerprint, runtime_versions=versions, dataset_fingerprint=data["fingerprint"], label_mapping=mapping,
                          total_images=len(data["rows"]), requested_images=args.max_images, device=args.device, started_at=time.time())
            if args.preflight:
                print(json.dumps({"sequence": spec["sequence"], "state": "preflight_ready", "images": len(data["rows"])}))
                return True
            import torch
            configure_npu(args.device)
            torch.set_num_threads(2)
            status.update(state='running', device_name=torch.npu.get_device_name(args.device))
            save(status_path, status)
            if spec['runner'] != 'hf':
                raise ValueError('This model uses the Transformers forward')
            records = hf_inference(spec, data, model_root, output, args.max_images, args.device, mapping)
            metrics = classification_metrics(records, spec) if args.max_images == 0 else None
            if metrics is not None:
                save(output / "metrics.json", {"metrics": metrics, "evaluation_images": len(data["rows"]), "dataset_relation": spec["dataset_relation"],
                                               "fidelity": spec["fidelity"], "official_reference": spec["official_reference"],
                                               "reference_check": spec["official_reference"]["comparison"], "run_fingerprint": fingerprint})
            status.update(state="complete" if args.max_images == 0 else "partial_complete", completed_images=len(select_rows(data, args.max_images)),
                          elapsed_seconds=time.time() - started, finished_at=time.time(),
                           backend_flags={'matmul_allow_hf32': torch.npu.matmul.allow_hf32,
                                          'conv_allow_hf32': torch.npu.conv.allow_hf32},
                           peak_allocated_bytes=torch.npu.max_memory_allocated(args.device))
            save(status_path, status)
            print(f"[{spec['sequence']}] {status['state']} -> {output}", flush=True)
            return True
        except Exception as error:
            # Do not replace evidence when a user tries to mix a changed protocol into old results.
            if old and old.get("run_fingerprint") and status.get("run_fingerprint") != old["run_fingerprint"]:
                traceback.print_exc()
                return False
            status.update(state="failed", error=str(error), traceback=traceback.format_exc(), elapsed_seconds=time.time() - started)
            save(status_path, status)
            traceback.print_exc()
            return False


def summarize(root):
    rows = []
    for spec in MANIFEST["models"]:
        path = root / spec["model_key"] / "status.json"
        state = json.loads(path.read_text()) if path.exists() else {"state": "not_started"}
        metric_path = path.parent / "metrics.json"
        metric_data = json.loads(metric_path.read_text()) if metric_path.exists() else {}
        rows.append({"sequence": spec["sequence"], "model_id": spec["model_id"], "state": state["state"],
                     "dataset": spec["dataset"], "dataset_relation": spec["dataset_relation"], "fidelity": spec["fidelity"],
                     "case_type": spec["case_type"], "special_tags": spec["special_tags"],
                     "completed_images": state.get("completed_images", 0), "metrics": metric_data.get("metrics"),
                     "official_reference": spec["official_reference"], "reference_check": metric_data.get("reference_check", "not_evaluated"),
                     "elapsed_seconds": state.get("elapsed_seconds"), "peak_allocated_bytes": state.get("peak_allocated_bytes"),
                     "error": state.get("error")})
    result = {"scope": MANIFEST["scope"], "models": rows, "counts": dict(collections.Counter(r["state"] for r in rows)),
              "dataset_relation_counts": dict(collections.Counter(r["dataset_relation"] for r in rows)),
              "fidelity_counts": dict(collections.Counter(r["fidelity"] for r in rows)),
              "special_tag_counts": dict(collections.Counter(t for r in rows for t in r["special_tags"])),
              "note": "仅统计本批 8 个唯一编号，不把冒烟或本批统计冒充 100 模型全项目完成数。"}
    save(root / "audit_summary.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--check-environment", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--max-images", type=int, default=10)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if args.max_images < 0:
        parser.error("max-images must be >=0")
    if args.check_environment:
        print(check_environment())
        return 0
    if args.summarize:
        summarize(args.output_root)
        return 0
    if len(MANIFEST["models"]) != 1:
        raise ValueError("Expected one model in this folder")
    selected = MANIFEST["models"]
    if args.describe:
        print(json.dumps(selected[0], ensure_ascii=False, indent=2))
        return 0
    return 0 if run(selected[0], args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
