from __future__ import annotations

import operator
import numpy as np

def encode_rle(mask) -> dict:
    """Encode a 2D mask; zero pixels are background, nonzero foreground."""
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f'COCO masks must be 2D, received shape {array.shape}')
    flat = np.asarray(array, dtype=bool).ravel(order='F')
    if flat.size:
        changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
        runs = np.diff(np.concatenate(([0], changes, [flat.size]))).tolist()
        if flat[0]:
            runs.insert(0, 0)
    else:
        runs = [0]
    characters = []
    for index, run in enumerate(runs):
        value = int(run) - (int(runs[index - 2]) if index > 2 else 0)
        while True:
            group = value & 31
            value >>= 5
            more = value != (-1 if group & 16 else 0)
            characters.append(chr((group | (32 if more else 0)) + 48))
            if not more:
                break
    return {'size': [int(array.shape[0]), int(array.shape[1])], 'counts': ''.join(characters)}

def _integer(value, role):
    try:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f'{role} must be an integer') from exc
    if result < 0:
        raise ValueError(f'{role} must be nonnegative')
    return int(result)

def _compressed_runs(text):
    if isinstance(text, bytes):
        try:
            text = text.decode('ascii')
        except UnicodeDecodeError as exc:
            raise ValueError('COCO RLE counts must contain ASCII characters') from exc
    runs = []
    position = 0
    while position < len(text):
        value, shift = (0, 0)
        while True:
            if position == len(text):
                raise ValueError('Truncated COCO RLE integer')
            group = ord(text[position]) - 48
            position += 1
            if not 0 <= group <= 63:
                raise ValueError('Invalid character in COCO RLE counts')
            value |= (group & 31) << shift
            shift += 5
            if not group & 32:
                if group & 16:
                    value |= -1 << shift
                break
        if len(runs) > 2:
            value += runs[-2]
        if value < 0:
            raise ValueError('COCO RLE contains a negative run length')
        runs.append(value)
    return runs

def decode_rle(rle) -> np.ndarray:
    """Decode compressed string/bytes or uncompressed counts to a bool mask."""
    try:
        size, counts = (rle['size'], rle['counts'])
        if len(size) != 2:
            raise ValueError('COCO RLE size must contain height and width')
    except (KeyError, TypeError) as exc:
        raise ValueError('COCO RLE requires size and counts') from exc
    height = _integer(size[0], 'height')
    width = _integer(size[1], 'width')
    if isinstance(counts, (str, bytes)):
        runs = _compressed_runs(counts)
    elif isinstance(counts, (list, tuple, np.ndarray)):
        runs = [_integer(value, 'run length') for value in counts]
    else:
        raise ValueError('COCO RLE counts must be a string, bytes, or integer sequence')
    total = height * width
    if sum(runs) != total:
        raise ValueError('COCO RLE run lengths do not match the declared image size')
    flat = np.zeros(total, dtype=bool)
    offset = 0
    for index, length in enumerate(runs):
        if index & 1:
            flat[offset:offset + length] = True
        offset += length
    return flat.reshape((height, width), order='F')
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import numpy as np
METRIC_KEYS = ('mIoU', 'IoU', 'Mask AP@[.50:.95]', 'AP50', 'AP75')
AP_KEYS = ('Mask AP@[.50:.95]', 'AP50', 'AP75')
REGION_AP_DEFINITION = 'class_region_ap_v1'
SCHEMA = 'segmentation-coco-bundle/v1'

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def encode_mask(mask):
    return encode_rle(mask)

def decode_mask(rle):
    return decode_rle(rle)

def _annotation(mask, image_id, category_id, annotation_id=None, score=None, iscrowd=0):
    rle = encode_mask(mask)
    result = {'image_id': image_id, 'category_id': int(category_id), 'segmentation': rle}
    if annotation_id is not None:
        ys, xs = np.nonzero(np.asarray(mask, bool))
        bbox = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)] if len(xs) else [0, 0, 0, 0]
        result.update(id=annotation_id, area=int(len(xs)), bbox=bbox, iscrowd=int(iscrowd))
    if score is not None:
        if not math.isfinite(float(score)):
            raise ValueError('instance score must be finite')
        result['score'] = float(score)
    return result

def validate_bundle(path):
    path = Path(path)
    manifest = json.loads((path / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema_version') != SCHEMA or manifest.get('complete') is not True:
        raise ValueError('unsupported or incomplete bundle manifest')
    required = {'ground_truth.json', 'predictions.json', 'semantic_ground_truth.json', 'semantic_predictions.json'}
    if set(manifest.get('payload_sha256', {})) != required:
        raise ValueError('incomplete payload hash manifest')
    for name, expected in manifest['payload_sha256'].items():
        if sha256(path / name) != expected:
            raise ValueError(f'payload hash mismatch: {name}')
    payload = {name: json.loads((path / name).read_text(encoding='utf-8')) for name in required}
    gt = payload['ground_truth.json']
    if 'image_artifacts_sha256' in manifest:
        hashes = manifest['image_artifacts_sha256']
        references = set()
        for item in gt['images']:
            artifacts = item.get('artifacts')
            if not artifacts or item['file_name'] != artifacts.get('image'):
                raise ValueError('image artifact coverage is incomplete')
            references.update([artifacts['image'], artifacts['valid_mask']])
            references.update((x['path'] for x in artifacts['originals']))
            for role in ('ground_truth', 'prediction'):
                masks = artifacts[role]
                references.update((masks[key] for key in ('mask', 'labels', 'preview', 'layout_preview') if key in masks))
                references.update((x['path'] for x in masks.get('instances', [])))
        if set(hashes) != references:
            raise ValueError('image artifact hash manifest does not match image references')
        for name, expected in hashes.items():
            candidate = path / name
            if Path(name).is_absolute() or not candidate.resolve().is_relative_to(path.resolve()):
                raise ValueError(f'invalid image artifact path: {name}')
            if not candidate.is_file() or sha256(candidate) != expected:
                raise ValueError(f'image artifact missing or hash mismatch: {name}')
    if gt['categories'] != manifest['categories']:
        raise ValueError('manifest and ground-truth categories differ')
    images = {im['id']: im for im in gt['images']}
    sample_ids = [x['sample_id'] for x in gt['images']]
    if len(images) != len(gt['images']) or len(set(sample_ids)) != len(sample_ids):
        raise ValueError('duplicate images or samples')
    if sample_ids != manifest['coverage_sample_ids'] or len(images) != manifest['expected_samples'] or len(images) != manifest['evaluated_samples']:
        raise ValueError('coverage mismatch in bundle')
    for im in images.values():
        if decode_mask(im['valid_mask']).shape != (im['height'], im['width']):
            raise ValueError('valid mask shape mismatch')
    for name in required:
        entries = payload[name]['annotations'] if name == 'ground_truth.json' else payload[name]
        for entry in entries:
            if entry['image_id'] not in images:
                raise ValueError('annotation references an unknown image')
            im = images[entry['image_id']]
            if decode_mask(entry['segmentation']).shape != (im['height'], im['width']):
                raise ValueError('annotation mask shape mismatch')
            if name == 'predictions.json' and (not math.isfinite(entry['score'])):
                raise ValueError('nonfinite prediction score')
    return (manifest, payload)

def _class_regions(annotations):
    groups = {}
    for ann in annotations:
        groups.setdefault(ann['image_id'], {}).setdefault(int(ann['category_id']), []).append(ann['segmentation'])
    return groups

def _union(rles, shape):
    result = np.zeros(shape, bool)
    for rle in rles:
        result |= decode_mask(rle)
    return result

def _coco_mask_ap(ground_truth, predictions, *, use_categories=True):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()) as log:
        coco_gt = COCO()
        coco_gt.dataset = ground_truth
        coco_gt.createIndex()
        if predictions:
            coco_dt = coco_gt.loadRes([{k: v for k, v in p.items() if k != 'bbox'} for p in predictions])
        else:
            coco_dt = COCO()
            coco_dt.dataset = {'images': ground_truth['images'], 'categories': ground_truth['categories'], 'annotations': []}
            coco_dt.createIndex()
        evaluator = COCOeval(coco_gt, coco_dt, 'segm')
        evaluator.params.imgIds = [im['id'] for im in ground_truth['images']]
        evaluator.params.useCats = int(use_categories)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return ({key: float(value) if value >= 0 else None for key, value in zip(AP_KEYS, evaluator.stats[:3])}, log.getvalue())

def _region_ap(manifest, payload):
    """COCO mask matching of class unions, independent of native instances.

    Constant scores are a declared proxy protocol, not recovered confidence.
    Canonical sample IDs fix COCO's otherwise order-sensitive score ties.
    """
    categories = manifest['categories']
    if manifest['task'] == 'binary' or len(categories) == 1:
        categories = [c for c in categories if int(c['id']) == manifest['foreground_id']]
    categories = sorted(categories, key=lambda c: int(c['id']))
    category_ids = {int(c['id']) for c in categories}
    gt_regions = _class_regions(payload['semantic_ground_truth.json'])
    pred_regions = _class_regions(payload['semantic_predictions.json'])
    images, actual, predicted = ([], [], [])
    ignored = 0
    for im in sorted(payload['ground_truth.json']['images'], key=lambda x: str(x['sample_id'])):
        valid = decode_mask(im['valid_mask'])
        if not valid.any():
            ignored += 1
            continue
        image_id = len(images) + 1
        images.append({'id': image_id, 'width': im['width'], 'height': im['height'], 'sample_id': im['sample_id']})
        shape = (im['height'], im['width'])
        present = set(gt_regions.get(im['id'], {})) | set(pred_regions.get(im['id'], {}))
        for cid in sorted(present & category_ids):
            for regions, destination, is_gt in ((gt_regions, actual, True), (pred_regions, predicted, False)):
                mask = _union(regions.get(im['id'], {}).get(cid, []), shape) & valid
                if mask.any():
                    destination.append(_annotation(mask, image_id, cid, annotation_id=len(destination) + 1 if is_gt else None, score=None if is_gt else 1.0))
    protocol = {'definition': REGION_AP_DEFINITION, 'metric_kind': 'derived_class_region_mask_ap', 'region_definition': 'one union mask per image and category, intersected with valid pixels', 'score_policy': 'constant 1.0 for every model; does not evaluate confidence ranking', 'tie_order': 'lexicographic sample_id, canonical image IDs, then category ID', 'tie_limitation': 'Equal-score COCO AP depends on this fixed sample order.', 'category_policy': 'foreground only for binary; all declared categories for multiclass', 'crowd_policy': 'class unions include all valid labelled pixels; native_instance_metrics separately retains native crowd-ignore rules', 'category_ids': [int(c['id']) for c in categories], 'iou_type': 'segm', 'iou_thresholds': [round(0.5 + 0.05 * i, 2) for i in range(10)], 'max_dets': [1, 10, 100], 'use_categories': True, 'evaluated_image_count': len(images), 'ignored_image_count': ignored, 'ground_truth_region_count': len(actual), 'prediction_region_count': len(predicted)}
    if not actual:
        return (dict.fromkeys(AP_KEYS), {key: 'No eligible class-region ground truth on valid pixels; region AP is undefined.' for key in AP_KEYS}, protocol)
    dataset = {'info': {'description': REGION_AP_DEFINITION}, 'images': images, 'categories': categories, 'annotations': actual}
    metrics, log = _coco_mask_ap(dataset, predicted)
    protocol['coco_summary'] = log
    reasons = {key: 'No eligible class-region ground truth.' for key, value in metrics.items() if value is None}
    return (metrics, reasons, protocol)

def _apply_forward_timing_override(result, path, output=None):
    """Apply a benchmark bound to this export, retaining its inference metadata."""
    metadata = result['metadata']
    model_id = metadata.get('model_id')
    if (not isinstance(model_id, str) or not model_id or model_id in ('.', '..')
            or '/' in model_id or '\\' in model_id):
        return result
    candidates = []
    for parent in Path(path).resolve().parents:
        if parent.name == 'result' and parent.parent.name == model_id and parent.parent.parent.name == 'Model':
            candidates.append(parent / 'forward_timing.json')
            break
    if output is not None:
        destination = Path(output).absolute().parent
        if (destination.name == 'result' and destination.parent.name == model_id
                and destination.parent.parent.name == 'Model'):
            candidates.append(destination / 'forward_timing.json')
    for candidate in candidates:
        if any(item.is_symlink() for item in (candidate, *list(candidate.parents)[:3])):
            raise ValueError(f'Forward timing override must not use symlinks: {candidate}')
        if not candidate.is_file():
            continue
        override = json.loads(candidate.read_text(encoding='utf-8'))
        if not isinstance(override, dict):
            raise ValueError(f'Forward timing override must be an object: {candidate}')
        identity = {'model_id': model_id, 'original_run_id': metadata.get('run_id'),
                    'bundle_manifest_sha256': result['bundle_manifest_sha256'],
                    'source_manifest_sha256': metadata.get('source_manifest_sha256')}
        # A new inference run must never inherit an older run's benchmark.
        if any(key in override and override[key] != value for key, value in identity.items()):
            continue
        if (override.get('schema_version') != 'segmentation-forward-timing-override/v1'
                or any(not isinstance(value, str) or not value or override.get(key) != value
                       for key, value in identity.items())):
            raise ValueError(f'Invalid forward timing override identity or schema: {candidate}')
        fields = override.get('forward_fields')
        required = {'total_forward_seconds', 'mean_forward_ms',
                    'forward_timed_sample_count', 'forward_time_reason'}
        if not isinstance(fields, dict) or set(fields) != required:
            raise ValueError(f'Invalid forward timing override fields: {candidate}')
        benchmark = override.get('benchmark_timing')
        provenance = override.get('provenance')
        if (not isinstance(benchmark, dict) or not isinstance(provenance, dict)
                or not isinstance(override.get('benchmark_environment'), dict)):
            raise ValueError(f'Missing forward timing benchmark context: {candidate}')
        original_timing = metadata.get('timing')
        if not isinstance(original_timing, dict):
            raise ValueError(f'Missing original timing for forward override: {candidate}')
        count = original_timing.get('sample_count')
        counts = (count, fields['forward_timed_sample_count'], benchmark.get('sample_count'),
                  benchmark.get('forward_timed_sample_count'))
        if any(type(value) is not int or value < 1 or value != count for value in counts):
            raise ValueError(f'Inconsistent forward timing sample counts: {candidate}')
        total, mean = fields['total_forward_seconds'], fields['mean_forward_ms']
        if (any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                for value in (total, mean))
                or not math.isclose(mean, total * 1000 / count, rel_tol=1e-9, abs_tol=1e-9)
                or fields['forward_time_reason'] is not None
                or any(type(benchmark.get(key)) not in (int, float) or benchmark[key] != fields[key]
                       for key in ('total_forward_seconds', 'mean_forward_ms'))):
            raise ValueError(f'Invalid or inconsistent forward timing measurements: {candidate}')
        # Only forward values come from the benchmark. Environment and pipeline
        # timing still describe the original inference; provenance identifies
        # the separate benchmark timing and environment in forward_timing.json.
        timing = dict(original_timing, **fields, forward_benchmark=dict(provenance))
        return dict(result, metadata=dict(metadata, timing=timing))
    return result


def evaluate_bundle(path, output=None):
    manifest, payload = validate_bundle(path)
    metrics = dict.fromkeys(METRIC_KEYS)
    reasons = {}
    gt = payload['ground_truth.json']
    categories = manifest['categories']
    class_ids = [int(c['id']) for c in categories]
    intersections, unions = (dict.fromkeys(class_ids, 0), dict.fromkeys(class_ids, 0))
    sg = _class_regions(payload['semantic_ground_truth.json'])
    sp = _class_regions(payload['semantic_predictions.json'])
    semantic_available = all((im['semantic_available'] for im in gt['images']))
    valid_pixel_count = 0
    if semantic_available:
        for im in gt['images']:
            shape = (im['height'], im['width'])
            valid = decode_mask(im['valid_mask'])
            valid_pixel_count += int(valid.sum())
            actual, predicted = (sg.get(im['id'], {}), sp.get(im['id'], {}))
            for cid in (set(actual) | set(predicted)) & set(class_ids):
                a, b = (_union(actual.get(cid, []), shape), _union(predicted.get(cid, []), shape))
                intersections[cid] += int(np.count_nonzero(a & b & valid))
                unions[cid] += int(np.count_nonzero((a | b) & valid))
        per_class = {str(cid): intersections[cid] / unions[cid] if unions[cid] else None for cid in class_ids}
        if manifest['task'] == 'binary' or len(class_ids) == 1:
            metrics['IoU'] = per_class.get(str(manifest['foreground_id']))
            reasons['mIoU'] = 'Binary task reports foreground IoU.'
            if metrics['IoU'] is None:
                reasons['IoU'] = 'Foreground union is empty over all valid pixels.'
        else:
            values = [v for v in per_class.values() if v is not None]
            metrics['mIoU'] = sum(values) / len(values) if values else None
            reasons['IoU'] = 'Multiclass task reports mIoU.'
            if not values:
                reasons['mIoU'] = 'No class has a nonempty union.'
    else:
        per_class = {}
        reasons.update(mIoU=manifest['metadata'].get('iou_reason') or 'No pixel segmentation prediction and ground truth.', IoU='No binary pixel segmentation prediction and ground truth.')
    native_metrics = dict.fromkeys(AP_KEYS)
    native_reasons = {}
    native_details = {'definition': 'native_instance_mask_ap', 'iou_type': 'segm', 'iou_thresholds': [round(0.5 + 0.05 * i, 2) for i in range(10)], 'max_dets': [1, 10, 100], 'use_categories': not manifest['class_agnostic']}
    if manifest['ap_supported']:
        native_metrics, log = _coco_mask_ap(gt, payload['predictions.json'], use_categories=not manifest['class_agnostic'])
        native_details['coco_summary'] = log
        native_reasons = {key: 'No eligible non-crowd instance ground truth.' for key, value in native_metrics.items() if value is None}
    else:
        native_reasons = {key: manifest.get('ap_reason') or 'No native instance annotations and scored instance predictions.' for key in AP_KEYS}
    if semantic_available and manifest['task'] != 'unsupported':
        region_metrics, region_reasons, ap_details = _region_ap(manifest, payload)
        metrics.update(region_metrics)
        reasons.update(region_reasons)
    else:
        ap_details = {'definition': REGION_AP_DEFINITION, 'metric_kind': 'unavailable_without_pixel_masks'}
        reasons.update({key: 'No pixel segmentation masks; class-region Mask AP is not applicable. See box_metrics for supported layout tasks.' for key in AP_KEYS})
    result = {'schema_version': 'segmentation-evaluation/v2', 'status': 'complete', 'metrics': metrics, 'metric_reasons': reasons, 'metric_scale': 'ratio [0,1]', 'per_class_iou': per_class, 'intersections': intersections, 'unions': unions, 'valid_pixel_count': valid_pixel_count, 'coverage': {'evaluated_samples': manifest['evaluated_samples'], 'expected_samples': manifest['expected_samples'], 'scope': manifest['metadata'].get('scope', 'full')}, 'protocol': {'task': manifest['task'], 'iou_aggregation': 'global pixel intersections / global unions', 'empty_union': 'null, excluded from macro average', 'ap': ap_details, 'native_instance_ap': native_details}, 'native_instance_metrics': native_metrics, 'native_instance_metric_reasons': native_reasons, 'bundle': str(Path(path).resolve()), 'bundle_manifest_sha256': sha256(Path(path) / 'manifest.json'), 'metadata': manifest['metadata']}
    result = _apply_forward_timing_override(result, path, output)
    if output is not None:
        atomic_json(output, result)
    return result
def main():
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Score a standard segmentation run")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    task = Path(__file__).resolve().parent
    run = args.run_dir.absolute()
    if any(p.is_symlink() for p in (run, *run.parents)):
        parser.error("Run path contains a symlink")
    run = run.resolve(strict=True)
    try:
        contributor, models, model, result, *_ = run.relative_to(task).parts
    except ValueError:
        parser.error("Select a run under segmentation/<contributor>/models/<model>/result")
    if models != "models" or result != "result":
        parser.error("Select a run under the model result directory")
    bundle = run / "coco_bundle"
    if bundle.is_symlink():
        parser.error("Bundle cannot be a symlink")
    output = (args.output or run / "results.json").absolute()
    if output.parent.resolve() != run or output.is_symlink():
        parser.error("Output must be a regular file in the run directory")
    scored = evaluate_bundle(bundle)
    if (scored.get("metadata") or {}).get("model_id") != model:
        parser.error("Scored model identity does not match the run directory")
    if args.output is None:
        scored["bundle"] = os.path.relpath(bundle, task / contributor / models / model)
    atomic_json(output, scored)
    print(json.dumps({"status": scored["status"], "model_id": model, "coverage": scored["coverage"],
                      "metrics": scored["metrics"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
