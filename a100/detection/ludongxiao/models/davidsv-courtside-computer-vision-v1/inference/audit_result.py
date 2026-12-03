"""Audit CourtSide's original ten-class network and two-class COCO projection."""
import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[3]
MODEL = 'Davidsv/CourtSide-Computer-Vision-v1'
REVISION = '2c66f41b89ec4614f652f52c1c9593d0c00a5fad'
WEIGHT = 'be98152dc5ddcf5552d2b71ae6480d2c6bcf360a1f2369e21b4dc66da442dfcb'
ANNOTATIONS = 'e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f'
EVALUATOR = '0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10'
PUBLISHED = {
    'model.pt': WEIGHT,
    'config.txt': '2329b0ecb23501df4ebcb512cbd304c841b54fd3414141e839eece43d558e4b5',
    'requirements.txt': 'e9c61f3cd000a5761d3eb04d0c2d0224df4cbb66efb56548a168155bafd06172',
}
IDS = {37, 43}
NATIVE = dict(enumerate([
    'racket', 'tennis_ball', 'bottom-dead-zone', 'court', 'left-doubles-alley',
    'left-service-box', 'net', 'right-doubles-alley', 'right-service-box', 'top-dead-zone',
]))
MAPPING = {0: 43, 1: 37}
CLASSES = {37: 'sports ball', 43: 'tennis racket'}
POLICY = dict(
    iou_type='bbox', iou_thresholds=[(50 + 5 * i) / 100 for i in range(10)],
    recall_thresholds=[i / 100 for i in range(101)], max_detections=[1, 10, 100],
    area_ranges=[[0, 1e10], [0, 1024], [1024, 9216], [9216, 1e10]],
    area_labels=['all', 'small', 'medium', 'large'], use_categories=True,
    score_unit='fraction', undefined_metric=None,
)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def content_digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def check_model_info(info, inspected):
    """The scored subset must not alter the publisher's complete detection head."""
    assert info['weight_sha256'] == WEIGHT and info['weight_revision'] == REVISION
    assert info['weight_source_path'] == 'model.pt'
    assert info['training_ultralytics_version'] == info['inference_ultralytics_version'] == '8.3.228'
    assert info['device'] == 'musa:0' and info['dtype'] == 'float32'
    assert info['input_size'] == [640, 640] and info['original_class_count'] == 10
    assert info['original_parameters_before_fusion'] == 2591790
    assert {int(key): value for key, value in info['original_names'].items()} == NATIVE
    assert info['category_mapping'] == [
        dict(model_id=key, model_name=NATIVE[key], category_id=value, coco_name=CLASSES[value])
        for key, value in MAPPING.items()]
    assert info['excluded_model_labels'] == {
        str(key): name for key, name in NATIVE.items() if key not in MAPPING}
    assert info['nms_confidence'] == 0.001 and info['nms_iou'] == 0.7
    assert info['nms_max_detections'] == 300 and info['nms_multi_label'] is True
    assert info['nms_device'] == 'cpu' and info['nms_agnostic'] is False
    assert info['nms_before_category_mapping'] is True
    assert info['extra_nms_after_category_mapping'] is False
    assert info['checkpoint_loading'] == 'weights_only=True with an explicit scanned 21-type allowlist'
    assert len(info['checkpoint_safe_globals']) == 21
    assert info['checkpoint_safe_globals'] == sorted(inspected['safe_globals'])
    assert info['math_settings'] == dict(
        dtype='float32', batch_size=1, float32_matmul_precision='highest')
    assert 'all original10 classes' in info['nms_scope'].lower()
    assert 'cross-domain' in info['evaluation_scope'].lower()
    assert 'all5000 images including negatives' in info['evaluation_scope'].lower()


def main():
    latest_path = ROOT / 'result/latest_run.json'
    latest = read(latest_path)
    assert latest['state'] == 'completed' and latest['model'] == MODEL
    folder = Path(latest['run_dir']).resolve(strict=True)
    assert folder.parent == (ROOT / 'result').resolve()
    run, info = read(folder / 'run.json'), read(folder / 'model_info.json')
    bundle = folder / 'standardized_detection'
    protocol, metrics = read(bundle / 'protocol.json'), read(bundle / 'metrics.json')
    original_path = PROJECT / 'dataset/coco2017/annotations/instances_val2017.json'
    official, actual = read(original_path), read(bundle / 'annotations.json')
    assert digest(original_path) == run['annotations_sha256'] == ANNOTATIONS
    assert len(official['images']) == 5000 and len(official['categories']) == 80
    assert len(official['annotations']) == 36781
    expected = dict(official,
                    categories=[row for row in official['categories'] if row['id'] in IDS],
                    annotations=[row for row in official['annotations'] if row['category_id'] in IDS])
    # Equality retains every original image and every selected annotation field,
    # including IDs, segmentation, bbox, area, iscrowd and any source metadata.
    assert actual == expected
    assert len(actual['annotations']) == 488
    assert {str(key): sum(row['category_id'] == key for row in actual['annotations'])
            for key in IDS} == {'37': 263, '43': 225}
    positive_ids = {row['image_id'] for row in actual['annotations']}
    assert len(positive_ids) == 255
    images = {row['id']: row for row in official['images']}
    assert len(images) == 5000
    image_ids = sorted(images)
    assert {row['id']: row['name'] for row in actual['categories']} == CLASSES
    assert {row['id']: row['name'] for row in run['categories']} == CLASSES
    assert run['completed_image_ids'] == protocol['completed_image_ids'] == image_ids
    assert run['model'] == protocol['model'] == metrics['model'] == MODEL
    assert run['schema'] == 'coco-bbox-inference/v1'
    assert run['scope'] == 'full' and run['dataset'] == 'coco2017_val'
    assert protocol['schema'] == metrics['protocol'] == 'model-eval/score-coco-bbox/v1'
    assert protocol['scoring_ready'] is True
    assert protocol['evaluation'] == metrics['evaluation'] == POLICY
    assert metrics['dataset'] == protocol['dataset']
    assert protocol['dataset']['id'] == 'coco2017_val' and protocol['dataset']['scope'] == 'full'
    assert protocol['dataset']['ground_truth'] == 'official'
    assert protocol['dataset']['ground_truth_source_sha256'] == ANNOTATIONS
    assert protocol['dataset']['category_ids'] == [37, 43]
    assert read(folder / 'inference_output.json') == dict(
        state='completed', task='detection', scoring_ready=True, bundles=['standardized_detection'])

    predictions = read(folder / 'predictions.json')
    assert isinstance(predictions, list) and 0 <= len(predictions) <= 5000 * 300
    assert len(predictions) == run['prediction_count'] == protocol['prediction_count']
    counts = {image_id: 0 for image_id in image_ids}
    for row in predictions:
        assert set(row) == {'image_id', 'category_id', 'bbox', 'score'}
        assert type(row['image_id']) is int and row['image_id'] in images
        assert type(row['category_id']) is int and row['category_id'] in IDS
        assert finite(row['score']) and 0 <= row['score'] <= 1
        assert isinstance(row['bbox'], list) and len(row['bbox']) == 4
        assert all(map(finite, row['bbox'])) and min(row['bbox'][2:]) > 0
        counts[row['image_id']] += 1
    assert max(counts.values()) <= 300
    prediction_hash = digest(folder / 'predictions.json')
    assert prediction_hash == digest(bundle / 'predictions.json') == run['predictions_sha256']
    assert protocol['artifact_sha256'] == metrics['input_sha256'] == {
        'annotations.json': digest(bundle / 'annotations.json'), 'predictions.json': prediction_hash}
    assert metrics['input_content_sha256'] == dict(
        annotations=content_digest(actual), predictions=content_digest(predictions))
    assert metrics['protocol_sha256'] == content_digest(protocol)
    del predictions

    with (folder / 'forward_timings.csv').open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ['image_id', 'file_name', 'forward_seconds']
        rows = list(reader)
    assert len(rows) == 5000 and [int(row['image_id']) for row in rows] == image_ids
    assert all(row['file_name'] == images[int(row['image_id'])]['file_name'] for row in rows)
    seconds = [float(row['forward_seconds']) for row in rows]
    assert all(math.isfinite(value) and value > 0 for value in seconds)
    total = math.fsum(seconds)
    assert run['timing']['actual_timed_images'] == 5000 and run['timing']['warmup_iterations'] == 20
    assert math.isclose(total, run['timing']['total_forward_seconds'], rel_tol=0, abs_tol=1e-9)
    assert math.isclose(1000 * total / 5000, run['timing']['average_forward_ms_per_image'],
                        rel_tol=0, abs_tol=1e-12)
    assert 'Synchronized original YOLO11 model forward' in run['timing']['scope']
    assert 'excludes reading, preprocessing, transfers, CPU NMS, coordinate scaling and saving' in run['timing']['scope']
    assert run['device'] == info['device'] == 'musa:0'
    assert run['math_settings'] == dict(dtype='float32', batch_size=1, tf32=False)
    assert metrics['scope'] == dict(
        images=5000, completed_images=5000, categories=2, predictions=run['prediction_count'],
        empty_prediction_images=sum(value == 0 for value in counts.values()))
    assert metrics['schema'] == 'model-eval/metrics/v1' and metrics['metric_unit'] == 'fraction'
    assert metrics['inference_executed'] is False and metrics['new_metric_policy'] is False
    assert all(value is None or (finite(value) and 0 <= value <= 1) for value in metrics['metrics'].values())
    assert finite(metrics['metrics']['AP']) and finite(metrics['metrics']['AP50'])
    assert {row['category_id']: row['name'] for row in metrics['per_category']} == CLASSES
    summary = read(folder / 'evaluation_summary.json')
    assert summary['state'] == 'completed' and summary['task'] == 'detection'
    assert len(summary['results']) == 1 and summary['results'][0]['metrics'] == metrics
    assert Path(summary['results'][0]['bundle']).resolve() == bundle.resolve()
    assert digest(PROJECT / 'detection/evaluate.py') == latest['evaluator_sha256'] == EVALUATOR

    source_path = ROOT / 'weights/source_manifest.json'
    source = read(source_path)
    assert source['repository'] == MODEL and source['revision'] == REVISION
    assert source['weight_bytes'] == 5488986 and source['sha256'] == PUBLISHED
    weight_hashes = {name: digest(ROOT / 'weights' / name) for name in PUBLISHED}
    assert weight_hashes == PUBLISHED
    assert (ROOT / 'weights/model.pt').stat().st_size == 5488986
    inspection_path = ROOT / 'sources/checkpoint_inspection.json'
    inspected = read(inspection_path)
    assert inspected['checkpoint_version'] == '8.3.228'
    assert {int(key): value for key, value in inspected['names'].items()} == NATIVE
    assert inspected['head_type'] == 'Detect' and inspected['head_nc'] == 10
    assert inspected['parameters'] == 2591790
    assert inspected['train_args']['imgsz'] == 640 and inspected['train_args']['iou'] == 0.7
    assert inspected['train_args']['max_det'] == 300
    check_model_info(info, inspected)

    runtime_path = ROOT / 'result/runtime_validation.json'
    runtime = read(runtime_path)
    assert runtime['status'] == 'passed' and runtime['model'] == MODEL
    assert runtime['tf32'] is False and runtime['annotations_sha256'] == ANNOTATIONS
    assert runtime['device_name'] == 'MTT S5000'
    assert runtime['physical_gpu'] == runtime['physical_device'] == '4'
    assert isinstance(runtime['torch'], str) and isinstance(runtime['torch_musa'], str)
    assert runtime['tolerances'] == dict(
        bbox_atol=0.05, bbox_rtol=1e-4, score_atol=1e-4, score_rtol=1e-3)
    assert {case['image_id'] for case in runtime['cases']} == {139, 872, 885}
    assert len(runtime['cases']) == 3
    for case in runtime['cases']:
        image = images[case['image_id']]
        assert case['file_name'] == image['file_name']
        assert case['image_sha256'] == digest(original_path.parents[1] / 'val2017' / image['file_name'])
        assert case['input_shape'] == [1, 3, 640, 640] and case['output_shape'] == [1, 14, 8400]
        for device in ('cpu', 'musa'):
            count = case[f'{device}_predictions_after_nms']
            assert type(count) is int and 0 <= count <= 300
            category_counts = case[f'{device}_predictions_by_category']
            assert isinstance(category_counts, dict) and set(category_counts) == {'37', '43'}
            assert all(type(value) is int and value >= 0 for value in category_counts.values())
            assert sum(category_counts.values()) == count
        assert finite(case['bbox_max_absolute_difference']) and case['bbox_max_absolute_difference'] >= 0
        assert finite(case['score_max_absolute_difference']) and case['score_max_absolute_difference'] >= 0
    check_model_info(runtime['model_info'], inspected)
    assert runtime['model_info'] == info

    evidence_paths = [latest_path, runtime_path, source_path, inspection_path,
                      *(ROOT / 'weights' / name for name in PUBLISHED),
                      PROJECT / 'detection/evaluate.py', ROOT / 'inference.py',
                      *sorted((ROOT / 'inference').glob('*.py')),
                      *(folder / name for name in ('run.json', 'model_info.json', 'predictions.json',
                         'forward_timings.csv', 'inference_output.json', 'evaluation_summary.json',
                         'standardized_detection/annotations.json', 'standardized_detection/predictions.json',
                         'standardized_detection/protocol.json', 'standardized_detection/metrics.json'))]
    evidence = {str(path): digest(path) for path in evidence_paths}
    snapshot = folder / 'evaluation_sources/source_sha256.json'
    if snapshot.is_file():
        snapshot_root = snapshot.parent.resolve()
        snapshot_hashes = read(snapshot)
        assert isinstance(snapshot_hashes, dict) and snapshot_hashes
        for name, expected_hash in snapshot_hashes.items():
            relative = Path(name)
            assert not relative.is_absolute() and '..' not in relative.parts
            path = (snapshot.parent / relative).resolve(strict=True)
            assert path.is_relative_to(snapshot_root) and path.is_file()
            assert digest(path) == expected_hash
        current_sources = {
            'inference.py': ROOT / 'inference.py',
            'detection/evaluate.py': PROJECT / 'detection/evaluate.py',
            **{f'inference/{path.name}': path for path in (ROOT / 'inference').glob('*.py')},
            **{f'weights/{name}': ROOT / 'weights' / name
               for name in ('source_manifest.json', 'config.txt', 'requirements.txt')},
            'sources/checkpoint_inspection.json': inspection_path,
        }
        for name, path in current_sources.items():
            assert snapshot_hashes[name] == digest(path)
        assert 'weights/model.pt' not in snapshot_hashes
        evidence[str(snapshot)] = digest(snapshot)
    report = dict(
        status='passed', model=MODEL, variant='Original YOLO11n CourtSide, explicit two-class cross-domain projection',
        run_dir=str(folder), images=5000, categories=actual['categories'], category_count=2,
        ground_truth_boxes=488, positive_images=255, ground_truth_by_category={'37': 263, '43': 225},
        predictions=run['prediction_count'], metrics=metrics['metrics'],
        average_forward_ms_per_image=1000 * total / 5000, total_forward_seconds=total,
        official_annotation_sha256=ANNOTATIONS, evaluator_sha256=EVALUATOR,
        weight_sha256=WEIGHT, weight_revision=REVISION, weight_file_sha256=weight_hashes,
        category_mapping=info['category_mapping'], evaluation_scope=info['evaluation_scope'], evidence_sha256=evidence,
    )
    # Publish the audit only after all checks succeed; a failed rerun cannot leave
    # a partly written evidence record.
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=folder,
                                     prefix='.delivery-audit-', suffix='.json', delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    temporary.replace(folder / 'delivery_audit.json')
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
