#!/usr/bin/env python3
"""Run Organika/sdxl-detector on S5000 and publish a project classification scoring bundle."""

import argparse
import csv
import hashlib
import json
import platform
import functools
import os
import socket
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path


import io
def now():
    return datetime.now(SHANGHAI).isoformat()

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def init_worker_threads(worker_id, *, output_dir):
    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    record = {"worker_id": worker_id, "pid": os.getpid(),
              "cpu_threads": torch.get_num_threads(),
              "cpu_interop_threads": torch.get_num_interop_threads()}
    if (record["cpu_threads"], record["cpu_interop_threads"]) != (1, 1):
        raise RuntimeError("DataLoader worker thread settings differ from 1/1")
    folder = Path(output_dir) / "worker_threads"
    folder.mkdir(exist_ok=True)
    (folder / f"worker_{worker_id}.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8")

class ImageCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, rows):
        indices, images = zip(*rows)
        pixels = self.processor(images=list(images), return_tensors="pt")["pixel_values"]
        return list(indices), pixels

MODEL_ID = 'Organika/sdxl-detector'
REVISION = 'b37fede8562cb72b89ec201c0987f96ba21b518a'
HASHES = {'config.json': '731cf7e077d0176022a89c542169bbee58a0b77ad7311d77deb1c5720c2ab6c2', 'preprocessor_config.json': '5f37dd312775083c2ca1bd85b5935989cb128eb7f803aae5ba88381e4a4786b5', 'model.safetensors': 'f8809f67fbbf4b455b13aaebf2bfc90192e7c6c881fd8efce0eb51fba9a06e5c'}
DATA_HASH = '7767d5285d009471175ac7985c60367d82a34088f29c67185da7af2c53b7975d'
DATASET = 'CIFAKE'
SPLIT = 'test'
EXPECTED_COUNT = 20000
MODEL_TYPE = 'swin'
CLASS_MAPPING = 'CIFAKE FAKE -> artificial (0), REAL -> human (1)'
LIMITATIONS = ['CIFAKE is a cross-dataset benchmark with 32x32 images and Stable Diffusion 1.4 fakes.']
POSITIVE_ID = 0
SIZE = 224
ROOT = Path(__file__).resolve().parent
LABELS = {0: 'artificial', 1: 'human'}
SHANGHAI = timezone(timedelta(hours=8))
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'


class Images:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from PIL import Image
        with Image.open(io.BytesIO(self.rows[index]['image']['bytes'])) as image:
            return index, image.convert('RGB')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--data-source', type=Path,
                        default=ROOT.parents[3] / 'dataset/CIFAKE/test-00000-of-00001.parquet')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.device < 0:
        parser.error('Device must be nonnegative')
    return args


def load_records(source, summary):
    import pyarrow
    import pyarrow.parquet as pq

    table = pq.read_table(source, columns=["image", "label"])
    features = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]
    names = features["label"]["names"]
    if names not in (["FAKE", "REAL"], {"0": "FAKE", "1": "REAL"}):
        raise ValueError(f"CIFAKE class order differs: {names}")
    records = table.to_pylist()
    if Counter(row["label"] for row in records) != {0: 10000, 1: 10000}:
        raise ValueError("Expected 10,000 FAKE and 10,000 REAL samples")
    for i, row in enumerate(records):
        row["sample_id"] = f"test/{i:05d}"
    summary["pyarrow_version"] = pyarrow.__version__
    return records


def evaluate(args, output, summary, log):
    import numpy as np
    import PIL
    import torch
    import torch_musa
    import transformers
    from torch.utils.data import DataLoader
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source = args.data_source.absolute()
    weights = ROOT / 'weights'
    if source.resolve(strict=True) != source or weights.resolve(strict=True) != weights:
        raise ValueError('Input paths must not depend on symlinks')
    if sha256(source) != DATA_HASH:
        raise ValueError(f'{DATASET} {SPLIT} file checksum differs')
    manifest = weights / "model_files.sha256"
    if manifest.is_symlink():
        raise ValueError("Weight manifest cannot be a symlink")
    lines = manifest.read_text(encoding="utf-8").splitlines()
    declared = {name: digest for digest, name in
                (line.split() for line in lines if line and not line.startswith("#"))}
    if f"# Revision: {REVISION}" not in lines or declared != HASHES:
        raise ValueError("Weight manifest differs from the pinned release")
    for name, expected in HASHES.items():
        if (weights / name).is_symlink() or sha256(weights / name) != expected:
            raise ValueError(f'Weight checksum differs: {name}')
    config = json.loads((weights / 'config.json').read_text())
    if config['model_type'] != MODEL_TYPE or {int(k): v for k, v in config['id2label'].items()} != LABELS:
        raise ValueError('Model architecture or binary class order differs')
    rows = load_records(source, summary)
    if len(rows) != EXPECTED_COUNT or len({row["sample_id"] for row in rows}) != EXPECTED_COUNT:
        raise ValueError(f"Unexpected {DATASET} {SPLIT} count or duplicate sample IDs")
    if set(Counter(row["label"] for row in rows)) != set(LABELS):
        raise ValueError("The dataset is missing a binary ground truth class")
    if not all(isinstance(row['image']['bytes'], bytes) and row['image']['bytes'] for row in rows):
        raise ValueError('Missing embedded image bytes')
    dataset = Images(rows)
    with (output / 'samples.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sample_id', 'label', 'image_sha256'])
        for row in rows:
            writer.writerow([row['sample_id'], row['label'],
                             hashlib.sha256(row['image']['bytes']).hexdigest()])
    log(f"Verified {DATASET} {SPLIT}: {len(rows):,} images and binary label mapping")
    if not torch.musa.is_available() or args.device >= torch.musa.device_count():
        raise RuntimeError('Selected MUSA device is unavailable')
    torch.musa.set_device(args.device)
    device = torch.device(f'musa:{args.device}')
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False
    processor = AutoImageProcessor.from_pretrained(str(weights), local_files_only=True, use_fast=False)
    model, loading = AutoModelForImageClassification.from_pretrained(
        str(weights), local_files_only=True, use_safetensors=True, weights_only=True,
        attn_implementation='eager', output_loading_info=True)
    if any(loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise ValueError(f'Checkpoint did not load strictly: {loading}')
    model = model.eval().to(device=device, dtype=torch.float32)
    if model.training or any(p.dtype != torch.float32 or p.device != device for p in model.parameters()):
        raise ValueError('Model parameter device or dtype differs')
    collator = ImageCollator(processor)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4, drop_last=False,
                        collate_fn=collator, multiprocessing_context='spawn', pin_memory=False,
                        worker_init_fn=functools.partial(init_worker_threads, output_dir=str(output)))
    limitations = LIMITATIONS
    summary.update(
        model_id=MODEL_ID, verified_model_revision=REVISION, model_file_sha256=HASHES,
        dataset={'id': DATASET, 'split': SPLIT, 'selected_count': len(rows),
                 'source': str(source), 'source_sha256': DATA_HASH},
        settings={'dtype': 'float32', 'attention': 'eager', 'batch_size': 32, 'workers': 4,
                  'warmup_batches': 1, 'cpu_threads': torch.get_num_threads(),
                  'cpu_interop_threads': torch.get_num_interop_threads(), 'amp_enabled': False,
                  'matmul_allow_tf32': bool(torch.backends.musa.matmul.allow_tf32),
                  'mudnn_allow_tf32': bool(torch.backends.mudnn.allow_tf32)},
        execution={'device': str(device), 'gpu': torch.musa.get_device_name(args.device),
                   'hostname': socket.gethostname(), 'pid': os.getpid(), 'python_executable': sys.executable},
        environment={'python': platform.python_version(), 'torch': torch.__version__,
                     'torch_musa': torch_musa.__version__, 'transformers': transformers.__version__,
                     'numpy': np.__version__, 'pillow': PIL.__version__},
        preprocessing=processor.to_dict(), positive_class={'id': POSITIVE_ID, 'name': LABELS[POSITIVE_ID]},
        limitations=limitations)
    predictions = []
    forward_seconds, batches, correct = 0.0, 0, 0
    true_positive, false_positive, false_negative = 0, 0, 0
    log(f'GPU {summary["execution"]["gpu"]} | {device} | FP32, eager, batch 32')
    with torch.inference_mode():
        for count in (1, 32):
            _, pixels = collator([dataset[i] for i in range(count)])
            if tuple(pixels.shape) != (count, 3, SIZE, SIZE):
                raise ValueError(f"Unexpected preflight input shape: {pixels.shape}")
            probe = model(pixel_values=pixels.to(device=device, dtype=torch.float32)).logits
            torch.musa.synchronize()
            if (tuple(probe.shape) != (count, 2) or probe.dtype != torch.float32
                    or probe.device != device or not torch.isfinite(probe).all().item()):
                raise ValueError(f"Invalid untimed output on {count} image(s)")
            del probe, pixels
        log("PASS | 单图与 32 张预热批通过")
        with (output / 'predictions.csv').open('x', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['sample_id', 'target_id', 'predicted_id', f'p_{LABELS[0]}', f'p_{LABELS[1]}'])
            for indices, pixels in loader:
                if tuple(pixels.shape[1:]) != (3, SIZE, SIZE):
                    raise ValueError(f'Unexpected input shape: {pixels.shape}')
                pixels = pixels.to(device=device, dtype=torch.float32)
                torch.musa.synchronize()
                start = time.perf_counter()
                logits = model(pixel_values=pixels).logits
                torch.musa.synchronize()
                forward_seconds += time.perf_counter() - start
                if tuple(logits.shape) != (len(indices), 2) or logits.dtype != torch.float32 or logits.device != device:
                    raise ValueError('Unexpected model output')
                logits = logits.cpu()
                if not torch.isfinite(logits).all().item():
                    raise ValueError('Nonfinite model output')
                ranks = logits.argsort(dim=1, descending=True, stable=True)
                probabilities = logits.softmax(dim=1)
                for i, rank, probability in zip(indices, ranks.tolist(), probabilities.tolist()):
                    name, target = rows[i]['sample_id'], rows[i]['label']
                    correct += int(rank[0] == target)
                    true_positive += int(rank[0] == 0 and target == 0)
                    false_positive += int(rank[0] == 0 and target == 1)
                    false_negative += int(rank[0] == 1 and target == 0)
                    writer.writerow([name, target, rank[0], *probability])
                    predictions.append({'sample_id': name, 'prediction': rank[0], 'topk': rank,
                                        'scores': [probability[c] for c in rank]})
                batches += 1
                summary['evaluated_count'] = len(predictions)
                if batches % 20 == 0 or len(predictions) == len(rows):
                    log(f'Progress {len(predictions)}/{len(rows)}')
                stream.flush()
    if len(predictions) != EXPECTED_COUNT or batches != (EXPECTED_COUNT + 31) // 32:
        raise ValueError('Full inference coverage differs')
    summary['settings']['worker_thread_records'] = [
        json.loads((output / 'worker_threads' / f'worker_{i}.json').read_text()) for i in range(4)]
    summary['accuracy'] = correct / len(rows)
    summary['precision'] = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    summary['recall'] = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    summary['timing'] = {'forward_seconds': forward_seconds, 'timed_images': len(rows),
                         'measured_batches': batches, 'forward_ms_per_image': 1000 * forward_seconds / len(rows),
                         'forward_scope': 'MUSA synchronized before and after forward; warmup, transfers, preprocessing and postprocessing excluded.'}
    annotation = {'schema': 'model-eval/classification-annotations/v1',
                  'categories': [{'id': k, 'name': v} for k, v in LABELS.items()],
                  'samples': [{'sample_id': row['sample_id'], 'label': row['label']} for row in rows]}
    sys.path.insert(0, str(ROOT / 'inference'))
    from classification import publish
    metadata = {'model': {'model_id': MODEL_ID, 'revision': REVISION}, 'dataset': summary['dataset'],
                'native_execution': [dict(summary['execution'], settings=summary['settings'])],
                'timing': summary['timing'], 'qualification': f'{DATASET} full {SPLIT}',
                'source': {'model_file_sha256': HASHES, 'dataset_sha256': DATA_HASH,
                           'inference_source_sha256': sha256(__file__),
                           'predictions_sha256': sha256(output / 'predictions.csv')},
                'conversion': {'class_mapping': CLASS_MAPPING, 'dropped_samples': 0},
                'limitations': limitations}
    publish(output / 'standardized_classification', annotation, predictions, metadata)
    (output / 'inference_output.json').write_text(json.dumps(
        {'state': 'completed', 'task': 'classification', 'bundles': ['standardized_classification']}))
    summary['status'] = 'completed'


def main():
    args = parse_args()
    output = (args.output_dir or ROOT / 'result' / datetime.now(SHANGHAI).strftime('full_s5000_%Y%m%d_%H%M%S_%f')).absolute()
    if output.resolve() != output or output == ROOT / 'result' or not output.is_relative_to(ROOT / 'result'):
        raise ValueError('Output must be inside this model result directory without symlinks')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'evaluator_source.py').write_bytes(Path(__file__).read_bytes())
    (output / 'classification_source.py').write_bytes((ROOT / 'inference/classification.py').read_bytes())
    summary = {'status': 'running', 'started_at': now(), 'evaluated_count': 0}
    code = 0
    with (output / 'run.log').open('x', encoding='utf-8') as stream:
        def log(message):
            line = f'[{now()}] {message}'
            print(line, flush=True)
            stream.write(line + '\n')
            stream.flush()
        log(f'Output directory: {output}')
        try:
            evaluate(args, output, summary, log)
        except (Exception, KeyboardInterrupt):
            code = 1
            summary['status'] = 'failed'
            summary['error'] = traceback.format_exc()
            log(summary['error'])
        finally:
            summary['finished_at'] = now()
            (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
            log(f'Summary: {output / "summary.json"}')
    return code


if __name__ == '__main__':
    sys.exit(main())
