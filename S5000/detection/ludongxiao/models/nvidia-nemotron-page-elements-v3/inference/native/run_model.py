"""Task-level evaluation for the excluded batch; reuses existing data readers."""
import argparse
import copy
import fcntl
import hashlib
import json
import math
import time
import adapters
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1]
import dataset_io as core

CORE_PATH = Path(core.__file__)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def runtime_versions():
    from importlib.metadata import version

    packages = ("torch", "torch-musa", "torchvision", "numpy", "Pillow", "huggingface-hub",
                "matplotlib", "pandas", "pycocotools")
    return {name: version(name) for name in packages}


def run_task(model, task, manifest, args):
    import torch
    output = args.output_root / model['model_key'] / task['key']
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        weight = MODEL / 'weights' / model['model_id'] / task['weight_file']
        dataset = copy.deepcopy(manifest['datasets'][task['dataset_id']])
        if (args.max_images == 10 and task['key'] == 'doclaynet'
                and not (args.dataset_root / dataset['archive']).is_file()
                and (args.dataset_root / 'doclaynet_test/DocLayNet_core_smoke10.zip').is_file()):
            dataset['archive'] = 'doclaynet_test/DocLayNet_core_smoke10.zip'
            dataset['coverage'] = 'original annotation and first ten PNGs'

        protocol = {'model_id': model['model_id'], 'task': task, 'dataset': dataset,
                    'weight_sha256': file_hash(weight), 'device': args.device, 'dtype': 'float32',
                    'input_size': model['protocol']['input_size'], 'conf': 0.001, 'nms_iou': 0.7,
                    'prediction_max_det': 300, 'COCO_maxDets': [1, 10, 100],
                    'runtime_versions': runtime_versions(), 'runner_sha256': file_hash(Path(__file__)),
                    'core_sha256': file_hash(CORE_PATH), 'fidelity': 'reference_baseline',
                    'dataset_relation': model['dataset']['relation']}
        protocol['adapter_sha256'] = file_hash(HERE / 'adapters.py')
        protocol['local_configs_sha256'] = {str(p.relative_to(weight.parent)): file_hash(p)
                                           for p in weight.parent.glob('*.json')}
        protocol.update(task.get('protocol_overrides', {}))
        if task['runner'] == 'nemotron_native':
            protocol['native_source_sha256'] = {str(p.relative_to(weight.parent)): file_hash(p)
                                                for p in weight.parent.rglob('*.py')}
        fingerprint = digest(protocol)
        status_path = output / 'status.json'
        old = json.loads(status_path.read_text()) if status_path.exists() else None
        if old and (old['protocol_fingerprint'] != fingerprint or old.get('max_images') != args.max_images):
            raise RuntimeError(f'Protocol changed; use a new output root: {output}')
        if old and old['state'] == 'complete':
            return True
        status = {'model_id': model['model_id'], 'sequence': model['sequence'], 'task': task['key'],
                  'state': 'running', 'max_images': args.max_images, 'protocol': protocol, 'protocol_fingerprint': fingerprint,
                  'smoke_passed': bool(old and old.get('smoke_passed')), 'started_at': time.time()}
        core.atomic_json(status_path, status)
        prepared = None
        try:
            if dataset['kind'] == 'coco_single_zip':
                prepared = core.prepare_coco_single_zip(dataset, args.dataset_root)
            elif dataset['kind'] == 'coco_directory':
                prepared = core.prepare_coco_directory(dataset, args.dataset_root)
            else:
                raise ValueError(f"Unexpected Nemotron dataset type: {dataset['kind']}")
            if 'category_collapse' in dataset:
                prepared.annotation = core.collapse_categories(prepared.annotation, dataset['category_collapse'])
            annotation = prepared.annotation
            images = annotation['images']
            image_ids = {i['id'] for i in images}
            assert images and len(image_ids) == len(images), 'Empty or duplicate image IDs'
            assert len({a['id'] for a in annotation['annotations']}) == len(annotation['annotations'])
            assert all(a['image_id'] in image_ids for a in annotation['annotations'])
            if dataset.get('expected_images') is not None:
                assert len(images) == dataset['expected_images'], (len(images), dataset['expected_images'])
            annotation_hash = digest(annotation)
            if old and old.get('annotation_sha256') and old['annotation_sha256'] != annotation_hash:
                raise RuntimeError('Ground truth changed; cannot resume')
            status['annotation_sha256'] = annotation_hash
            from npu_runtime import ForwardTiming
            timing = ForwardTiming()
            model_names, predictor = adapters.load_nemotron(weight, task, args.device, timing)
            aliases = task.get('model_label_aliases', {})
            model_names = {i: n for i, n in model_names.items() if n not in task.get('exclude_model_labels', [])}
            mapped_names = {i: aliases.get(name, name) for i, name in model_names.items()}
            mapping = core.label_mapping(mapped_names, annotation['categories'])
            # The benchmark covers only explicitly matched classes. Keep all images,
            # including negatives, and never create pseudo ground truth for other labels.
            annotation['categories'] = [c for c in annotation['categories'] if c['id'] in mapping.values()]
            annotation['annotations'] = [a for a in annotation['annotations'] if a['category_id'] in mapping.values()]
            core.atomic_json(output / 'annotations.coco.json', core.ensure_coco_fields(annotation))
            counts = Counter(a['category_id'] for a in annotation['annotations'])
            covered = list(dict.fromkeys(model_names[i] for i, c in mapping.items() if counts[c] > 0))
            coverage = {'model_labels': model_names, 'mapping': mapping, 'covered_labels': covered,
                        'missing_labels': [n for n in model_names.values() if n not in covered],
                        'covered_count': len(covered), 'total_model_classes': len(set(model_names.values())),
                        'gt_instances_per_class': {c['name']: counts[c['id']] for c in annotation['categories']}}
            assert covered, 'No matched class has ground-truth instances'
            status.update({'coverage': coverage, 'total_images': len(images)})
            core.atomic_json(status_path, status)
            predictions_path = output / 'predictions.jsonl'
            records = core.read_jsonl(predictions_path)
            existing = {r['image_id'] for r in records}
            assert len(existing) == len(records) and existing <= image_ids, 'Invalid checkpoint image IDs'
            selected = images[:args.max_images] if args.max_images else images
            torch.musa.reset_peak_memory_stats(0)
            for index, info in enumerate(selected, 1):
                if info['id'] in existing:
                    continue
                raw = predictor(prepared.read_image(info))
                detections = []
                for box, score, label in raw:
                    assert all(math.isfinite(float(v)) for v in [*box, score]), 'Non-finite prediction'
                    if label not in mapping:
                        continue
                    x1, y1, x2, y2 = box
                    assert x2 >= x1 and y2 >= y1 and 0 <= score <= 1
                    detections.append({'image_id': info['id'], 'category_id': mapping[label],
                                       'bbox': [x1, y1, x2-x1, y2-y1], 'score': score})
                core.append_jsonl(predictions_path, {'image_id': info['id'], 'detections': detections})
                if index == 1 or index % 100 == 0 or index == len(selected):
                    print(f"[{model['sequence']}:{task['key']}] {index}/{len(selected)}", flush=True)
            records = core.read_jsonl(predictions_path)
            completed = {r['image_id'] for r in records}
            assert {i['id'] for i in selected} <= completed
            status.update({'completed_images': len(completed), 'state': 'partial_complete',
                           'smoke_passed': len(selected) >= min(10, len(images))})
            if args.max_images == 0:
                assert completed == image_ids and len(records) == len(images)
                predictions = [p for r in records for p in r['detections']]
                core.atomic_json(output / 'predictions.json', predictions)
                status.update(state="complete")
            status['peak_npu_memory_bytes'] = torch.musa.max_memory_allocated(0)
            timing.save(output)
            return True
        except Exception as exc:
            import traceback
            traceback.print_exc()
            status.update({'state': 'failed', 'error': repr(exc)})
            return False
        finally:
            if prepared:
                prepared.close()
            status['elapsed_seconds'] = time.time() - status['started_at']
            core.atomic_json(status_path, status)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-images', type=int, default=10)
    parser.add_argument('--device', choices=['musa:0'], default='musa:0')
    parser.add_argument('--dataset-root', type=Path, default=(MODEL / '../../../../dataset').resolve())
    parser.add_argument('--output-root', type=Path, default=MODEL / 'result/run_smoke/native')
    parser.add_argument('--task', choices=['doclaynet', 'infodet'])
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((HERE / 'models.json').read_text())
    if len(manifest['models']) != 1:
        raise ValueError('Expected one model in this folder')
    model = manifest['models'][0]
    if args.describe:
        print(json.dumps(model, ensure_ascii=False, indent=2))
        return 0
    if not model['tasks']:
        raise RuntimeError(model['next_action'])
    if args.max_images < 0 or (args.task and not args.max_images):
        parser.error('A task filter requires a positive smoke image limit')
    tasks = [task for task in model['tasks'] if not args.task or task['key'] == args.task]
    dataset_sources = {}
    for task in tasks:
        definition = manifest['datasets'][task['dataset_id']]
        if definition.get('archive'):
            path = args.dataset_root / definition['archive']
            smoke_archive = args.dataset_root / 'doclaynet_test/DocLayNet_core_smoke10.zip'
            if not path.is_file() and task['key'] == 'doclaynet' and args.max_images == 10:
                path = smoke_archive
        else:
            path = args.dataset_root / definition['path'] / definition['annotation']
        if not path.is_file():
            parser.error(f"Missing dataset input for {task['key']}: {path}")
        dataset_sources[task['key']] = str(path.relative_to(args.dataset_root))
    core.atomic_json(args.output_root / 'dataset_scope.json', {
        'selected_tasks': [task['key'] for task in tasks],
        'unselected_tasks': [task['key'] for task in model['tasks'] if task not in tasks],
        'dataset_sources': dataset_sources,
    })
    from npu_runtime import initialize, install_nms
    initialize()
    library = install_nms()
    ok = True
    for task in tasks:
        ok = run_task(model, task, manifest, args) and ok
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
