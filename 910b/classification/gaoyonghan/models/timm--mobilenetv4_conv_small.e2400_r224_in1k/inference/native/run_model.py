from imagenet_input import frozen_directory_index
#!/usr/bin/env python3
"""Eight frozen classification protocols; no implicit weight/data downloads at inference."""
import argparse
import re
import collections
import contextlib
import csv
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import traceback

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


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_model(spec):
    root = Path(MANIFEST["model_root"]) / spec["model_id"]
    for name, expected in spec["files"].items():
        path = root / name
        if not path.is_file() or path.stat().st_size != expected["size"] or digest(path) != expected["sha256"]:
            raise RuntimeError(f"Missing/changed frozen model asset: {path}")
    return root


def normal_label(label):
    return " ".join(label.replace("_", " ").split())


def prepare_dataset(limit):
    """Validate the frozen ImageNet labels and locate the existing unpacked images."""
    dataset = Path(MANIFEST['dataset_root'])
    return frozen_directory_index(dataset / 'ImageNet', dataset / 'prepared/imagenet1k_val',
                                  MANIFEST['datasets']['imagenet'], canonical,
                                  use_prepared=True, limit=limit)


def select_rows(data, limit):
    return data["rows"] if limit == 0 else data["rows"][:limit]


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


def native_evaluate(spec, data, model_root, output, limit, device):
    import torch
    from classification_capture import accuracy_capture

    if spec['runner'] != 'timm':
        raise ValueError('This model requires the frozen timm evaluator')
    path = RUNTIME / 'timm/validate.py'
    if digest(path) != MANIFEST['timm_source']['npu_sha256']:
        raise ValueError(f'The NPU evaluator differs from the verified source: {path}')
    official = load_module('classification8_official_timm', path)
    official.setup_default_logging()
    cfg = spec['config']['pretrained_cfg']
    size = cfg.get('test_input_size', cfg['input_size'])
    args = official.parser.parse_args([
        '--data-dir', data['folder'], '--split', 'val', '--model', spec['model_id'].split('/')[1],
        '--checkpoint', str(model_root / spec['weight_file']), '--device', device,
        '--batch-size', str(spec['batch_size']), '--workers', '2', '--no-prefetcher',
        '--input-size', *map(str, size), '--crop-pct', str(cfg.get('test_crop_pct', cfg['crop_pct'])),
        '--interpolation', cfg['interpolation'], '--num-classes', '1000'])
    create = official.create_dataset
    all_samples = {(r['path'], r['label']) for r in data['rows']}
    selected_rows = select_rows(data, limit)
    selected_samples = {(r['path'], r['label']) for r in selected_rows}

    def checked_dataset(*args, **kwargs):
        dataset = create(*args, **kwargs)
        if (dataset.reader.class_to_idx != {name: i for i, name in enumerate(data['classes'])}
                or len(dataset.reader.samples) != len(all_samples)
                or set(dataset.reader.samples) != all_samples):
            raise ValueError('timm input differs from the frozen validation index')
        if limit:
            dataset.reader.samples = [sample for sample in dataset.reader.samples if sample in selected_samples]
        return dataset

    official.create_dataset = checked_dataset
    with (output / 'official_evaluator.log').open('a') as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
        with accuracy_capture(official, output, selected_rows):
            metrics = official.validate(args)
        print(json.dumps(metrics), flush=True)
    elapsed = metrics.pop('npu_forward_seconds')
    save(output / 'timing.json', {'forward_seconds': elapsed, 'timed_images': len(selected_rows)})
    return {'top1_percent': float(metrics['top1']), 'top5_percent': float(metrics['top5'])}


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
            data = prepare_dataset(args.max_images)
            mapping = list(range(len(data["classes"])))
            from classification_capture import snapshot_gt
            snapshot_gt(output, select_rows(data, args.max_images), mapping)
            fingerprint = canonical({"spec": spec, "versions": versions, "dataset": data["fingerprint"], "mapping": mapping,
                                     "runner_sha256": digest(__file__), "timm_source": MANIFEST["timm_source"], "device": args.device})
            if old and old.get("run_fingerprint") and old["run_fingerprint"] != fingerprint:
                raise RuntimeError("Frozen protocol changed; use a NEW OUTPUT_ROOT. Old results were not overwritten.")
            if old and (old["state"] == "complete" or old["state"] == "partial_complete" and old.get("requested_images") == args.max_images):
                if old["state"] == "complete":
                    saved_metrics = json.loads((output / "metrics.json").read_text())
                    assert saved_metrics["run_fingerprint"] == fingerprint and saved_metrics["evaluation_images"] == len(data["rows"])
                print(f"[{spec['sequence']}] 已完成当前范围，跳过", flush=True)
                return True
            status.update(run_fingerprint=fingerprint, runtime_versions=versions, dataset_fingerprint=data["fingerprint"], label_mapping=mapping,
                          total_images=len(data["rows"]), requested_images=args.max_images, device=args.device, started_at=time.time())
            if args.preflight:
                print(json.dumps({"sequence": spec["sequence"], "state": "preflight_ready", "images": len(data["rows"])}))
                return True
            import torch
            import torch_npu
            if not re.fullmatch(r'npu:[0-9]+', args.device) or not torch.npu.is_available():
                raise ValueError('An available Ascend npu:x device is required')
            torch.set_num_threads(2)
            torch.npu.set_device(args.device)
            torch.npu.matmul.allow_hf32 = False
            torch.npu.conv.allow_hf32 = False
            torch.npu.reset_peak_memory_stats(args.device)
            status['npu_name'] = torch.npu.get_device_name(args.device)
            status['state'] = 'running'
            save(status_path, status)
            metrics = native_evaluate(spec, data, model_root, output, args.max_images, args.device)
            if metrics is not None:
                save(output / "metrics.json", {"metrics": metrics, "evaluation_images": len(select_rows(data, args.max_images)), "dataset_relation": spec["dataset_relation"],
                                               "fidelity": spec["fidelity"], "official_reference": spec["official_reference"],
                                               "reference_check": spec["official_reference"]["comparison"], "run_fingerprint": fingerprint})
            status.update(state="complete" if args.max_images == 0 else "partial_complete", completed_images=len(select_rows(data, args.max_images)),
                          elapsed_seconds=time.time() - started, finished_at=time.time(),
                          backend_flags={'matmul_allow_hf32': False, 'conv_allow_hf32': False})
            status['peak_allocated_bytes'] = torch.npu.max_memory_allocated(args.device)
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
    parser.add_argument("--output-root", type=Path, default=Path(MANIFEST["result_root"]))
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
