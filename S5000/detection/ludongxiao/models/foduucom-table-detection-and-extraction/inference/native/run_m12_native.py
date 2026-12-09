"""M12 native Ultralytics 8.0.43 validation; keep prior COCO results intact.

Evidence: model card/config.json and best.pt train_args/version. Validation
conf=.001/iou=.7/max_det=300 differ from the card's predict() demonstration.
The author's exact split identity, validation batch and full environment are
not established. These runs are controlled comparisons, not certified replicas.
"""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path
import zipfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'weights/foduucom/table-detection-and-extraction'
WEIGHT_SHA = '60f9c0d863af2c53c6f8c041bf7c4b7cf80dfb3e0383f03224c3f94b6f939c75'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str, allow_nan=False))
    tmp.replace(path)


def prepare(split, data_root, workspace):
    root = data_root / 'tablebordernet_test/test'
    if split == 'valid':
        with zipfile.ZipFile(data_root / 'tablebordernet_valid/data/valid.zip') as archive:
            for member in archive.namelist():
                path = Path(member)
                if len(path.parts) == 3 and path.parts[:2] in (('valid','images'), ('valid','labels')):
                    target = workspace / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(member))
        root = workspace / 'valid'
    images = sorted(p for p in (root / 'images').iterdir() if p.suffix.lower() in ['.jpg', '.jpeg', '.png'])
    labels = list((root / 'labels').glob('*.txt'))
    expected = 70 if split == 'valid' else 34
    if len(images) != expected or {p.stem for p in images} != {p.stem for p in labels}:
        raise ValueError(f'{split}: expected {expected} paired images/labels')
    manifest, counts = [], Counter()
    for image in images:
        label = root / 'labels' / (image.stem + '.txt')
        for row in label.read_text().splitlines():
            if not row.strip():
                continue
            values = list(map(float, row.split()))
            if len(values) != 5 or values[0] not in [0, 1] or not all(0 <= v <= 1 for v in values[1:]) or min(values[3:]) <= 0:
                raise ValueError(f'Invalid YOLO label: {label}: {row}')
            counts[int(values[0])] += 1
        manifest.append({'source': 'foduucom/table-detection-yolo', 'split': split,
                         'image': str(image), 'label': str(label),
                         'image_sha256': sha(image), 'label_sha256': sha(label)})
    if set(counts) != {0, 1}:
        raise ValueError(f'{split} does not contain both classes')
    return root, manifest, dict(counts)


def evaluate(split, args, workspace):
    from importlib import import_module
    from importlib.metadata import version as package_version, PackageNotFoundError
    def version(name):
        try:
            return package_version(name)
        except PackageNotFoundError:
            return "not-installed-or-no-metadata"

    import ultralytics
    from npu_runtime import initialize, ForwardTiming, torch
    from npu_predictor import torchvision

    device = initialize()
    timing = ForwardTiming()
    from ultralytics.cfg import get_cfg
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.utils import metrics as native_metrics
    native_val = import_module('ultralytics.models.yolo.detect.val')

    # Use the installed framework; record its version in the run protocol.
    if sha(MODEL / 'best.pt') != WEIGHT_SHA:
        raise RuntimeError('Checkpoint changed; previously audited train_args no longer applicable')
    root, manifest, counts = prepare(split, args.dataset_root, workspace)
    out = args.output_root / split
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Both val and test keys are explicit; do not relabel test as validation.
        yaml = out / 'data.yaml'
        selected = manifest[:args.max_images] if args.max_images else manifest
        images = out / 'images.txt'
        images.write_text(''.join(item['image'] + '\n' for item in selected))
        counts = Counter(int(row.split()[0]) for item in selected
                         for row in Path(item['label']).read_text().splitlines() if row.strip())
        content = f'path: {json.dumps(str(out))}\ntrain: images.txt\nval: images.txt\ntest: images.txt\nnames: [bordered, borderless]\n'
        yaml.write_text(content)
        options = dict(data=str(yaml), split='val' if split == 'valid' else 'test',
                       task='detect', mode='val', imgsz=640, conf=.001, iou=.7,
                       max_det=300, agnostic_nms=False, single_cls=False,
                       batch=1, workers=0, device=device, half=False, rect=True,
                       augment=False, save_json=True, save_txt=False, plots=False,
                       project=str(args.output_root), name=split, exist_ok=True, verbose=True)
        protocol = {'sequence': 12, 'model': 'foduucom/table-detection-and-extraction',
                    'weight_sha256': WEIGHT_SHA, 'source_files': selected,
                    'instances_per_class': counts, 'options': options,
                    'software': {n: version(n) for n in ['ultralytics', 'ultralyticsplus', 'torch', 'torchvision', 'numpy', 'Pillow']},
                    'script_sha256': sha(Path(__file__)),
                    'native_validator_sha256': sha(Path(native_val.__file__)),
                    'native_metrics_sha256': sha(Path(native_metrics.__file__)),
                    'checkpoint_evidence': {'version': '8.0.43', 'train_mode': 'train',
                                            'split': 'val', 'imgsz': 640, 'conf': .001, 'iou': .7, 'max_det': 300},
                    'model_card_predict_example_not_used_for_val': {'conf': .25, 'iou': .45, 'max_det': 1000},
                    'official_reference_AP50': .962,
                    'official_comparable': False,
                    'limitations': ['Exact author split file list is not published; checkpoint only says val.',
                                    'Native 8.0.43 validator/AP implementation, not COCOeval.',
                                    'PyTorch with Ascend extension and FP32.',
                                    'Standalone validation batch=1, FP32, rectangular batching.',
                                    'Training-time validation and standalone validation have different precision settings.',
                                    'Changing split/version/scoring simultaneously cannot isolate the original gap.']}
        fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True, default=str).encode()).hexdigest()
        status_path = out / 'status.json'
        if status_path.exists():
            old = json.loads(status_path.read_text())
            if old['fingerprint'] != fingerprint:
                previous_protocol = dict(old['protocol'])
                current_protocol = json.loads(json.dumps(protocol, default=str))
                previous_protocol.pop('script_sha256', None)
                current_protocol.pop('script_sha256', None)
                if old['state'] != 'failed' or previous_protocol != current_protocol:
                    raise ValueError('Protocol/data changed. Preserve this output and choose a new version directory.')
                # Retain the failed attempt when retrying a script-only fix.
                write(out / f"status.failed.{old['fingerprint']}.json", old)
            if old['state'] == 'complete':
                print(f'Already complete: {out}')
                return
        status = {'state': 'running', 'fingerprint': fingerprint, 'protocol': protocol}
        write(status_path, status)
        try:
            print(f'Native validation: {split}, {len(manifest)} images, {counts}', flush=True)
            from ultralytics.nn.autobackend import AutoBackend
            from unittest.mock import patch

            backend_forward = AutoBackend.forward
            def forward(backend, image, *params, **kwargs):
                if image.device != device:
                    raise RuntimeError(f'Unexpected input device: {image.device}')
                return timing.call(backend_forward, backend, image, *params, **kwargs)

            class CoverageValidator(DetectionValidator):
                def update_metrics(self, preds, batch):
                    seen.extend(Path(path).stem for path in batch['im_file'])
                    return super().update_metrics(preds, batch)

            seen = []
            validator = CoverageValidator(args=get_cfg(overrides=options), save_dir=out)
            with patch.object(AutoBackend, 'forward', forward):
                validator(model=str(MODEL / 'best.pt'))
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'output_format'))
            from detection import capture_yolo_ground_truth
            capture_yolo_ground_truth(validator)
            timing.save(out)
            write(out / 'coverage.json', {'images': len(seen), 'image_ids': seen})
            if sorted(seen) != sorted(Path(row['image']).stem for row in selected):
                raise ValueError('Native loader coverage differs from selected samples')
            if validator.seen != len(selected) or validator.metrics.nt_per_class.tolist() != [counts[0], counts[1]]:
                raise ValueError('Native loader count differs from source audit; inspect corrupt/duplicate labels')
            if validator.names != {0: 'bordered', 1: 'borderless'}:
                raise ValueError(f'Unexpected model class mapping: {validator.names}')
            scores = {k: float(v) for k, v in validator.metrics.results_dict.items()}
            per_class = {}
            for i, c in enumerate(validator.metrics.ap_class_index):
                per_class[validator.names[int(c)]] = dict(zip(
                    ['precision', 'recall', 'AP50', 'AP'], map(float, validator.metrics.class_result(i))))
            result = {'split': split, 'images': validator.seen, 'unit': 'fraction_0_to_1',
                      'metrics': scores, 'per_class': per_class, 'official_reference_AP50': .962,
                      'AP50_difference_percentage_points': 100 * (scores['metrics/mAP50(B)'] - .962),
                      'official_comparable': False, 'actual_validator_args': vars(validator.args),
                      'actual_half': bool(validator.args.half), 'device': str(device)}
            write(out / 'metrics.json', result)
            status.update(state='complete', completed_images=validator.seen)
            print(f'Completed {split}: {scores}', flush=True)
        except BaseException as exc:
            status.update(state='failed', error=repr(exc))
            raise
        finally:
            write(status_path, status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['valid', 'test', 'both'], default='both')
    parser.add_argument('--device', choices=['musa:0'], default='musa:0')
    parser.add_argument('--max-images', type=int, choices=[0,10], default=0)
    parser.add_argument('--dataset-root', type=Path, default=ROOT / '../../../../dataset')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'result/run_001/m012')
    args = parser.parse_args()
    with TemporaryDirectory(prefix='tablebordernet-') as work:
        for split in (['valid', 'test'] if args.split == 'both' else [args.split]):
            evaluate(split, args, Path(work))


if __name__ == '__main__':
    main()
