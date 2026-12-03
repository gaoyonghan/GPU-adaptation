"""Check coverage, conversion against Ultralytics, source splits, and timing sums."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'inference'))
from coco_output import read_json, sha256, write_json
import numpy as np
from PIL import Image
from ultralytics.utils.ops import segments2boxes

PROJECT = ROOT.parents[3]
DATASET = PROJECT / 'dataset/courtside-original-sources'
source = DATASET / 'tennis-court-keypoints-v1'
latest = read_json(ROOT / 'result/latest_original_run.json')
assert latest['state'] == 'completed' and len(latest['runs']) == 1
run = Path(latest['runs'][0]['run_dir'])
record = read_json(run / 'run.json')
gt = read_json(source / 'annotations/instances_valid.json')
manifest = read_json(source / 'dataset_manifest.json')
assert record['dataset'] == 'tennis-court-keypoints-v1_valid'
assert len(gt['images']) == len(record['completed_image_ids']) == 60
assert len(gt['annotations']) == 474 and len(gt['categories']) == 8
assert set(record['completed_image_ids']) == {x['id'] for x in gt['images']}
assert sha256(source / 'annotations/instances_valid.json') == record['annotations_sha256']
assert read_json(run / 'standardized_detection/annotations.json') == gt
for file in manifest['files']:
    assert sha256(source / file['path']) == file['sha256']
image_map = {im['id']: im for im in gt['images']}
maximum_error = 0.
for box in gt['annotations']:
    label = source / box['source_label']
    values = list(map(float, label.read_text().splitlines()[box['source_line']-1].split()))
    assert int(values[0]) + 3 == box['category_id']
    points = np.asarray(values[1:], dtype=np.float32).reshape(-1, 2)
    cx, cy, w, h = segments2boxes([points])[0]
    im = image_map[box['image_id']]
    expected = [(float(cx)-float(w)/2)*im['width'], (float(cy)-float(h)/2)*im['height'],
                float(w)*im['width'], float(h)*im['height']]
    maximum_error = max(maximum_error, max(abs(a-b) for a,b in zip(expected, box['bbox'])))
    np.testing.assert_allclose(expected, box['bbox'], atol=1e-4, rtol=1e-6)
    assert box['area'] == box['bbox'][2] * box['bbox'][3]
rows = list(csv.DictReader((run / 'forward_timings.csv').open()))
assert [int(row['image_id']) for row in rows] == record['completed_image_ids']
total = math.fsum(float(row['forward_seconds']) for row in rows)
assert total == record['timing']['total_forward_seconds']
assert total * 1000 / len(rows) == record['timing']['average_forward_ms_per_image']
assert sha256(run / 'predictions.json') == record['predictions_sha256']
predictions = read_json(run / 'predictions.json')
assert len(predictions) == record['prediction_count'] == 584
assert all(p['category_id'] in range(3, 11) and p['image_id'] in image_map for p in predictions)
metrics = read_json(run / 'standardized_detection/metrics.json')
assert metrics['scope']['completed_images'] == 60 and metrics['scope']['categories'] == 8
assert read_json(run / 'runtime_validation.json')['status'] == 'passed'
assert sha256(PROJECT / 'detection/evaluate.py') == '0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10'
duplicates = {}
for mode in ['file_bytes', 'decoded_rgb']:
    groups = defaultdict(list)
    for split in ['train', 'valid', 'test']:
        for path in sorted((source / 'source' / split / 'images').iterdir()):
            if mode == 'file_bytes':
                digest = sha256(path)
            else:
                with Image.open(path) as image:
                    rgb = image.convert('RGB')
                    digest = hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
            groups[digest].append(dict(split=split, file=path.name))
    repeated = [v for v in groups.values() if len(v) > 1]
    train_overlap = [x for group in groups.values() if any(y['split']=='train' for y in group)
                     for x in group if x['split']=='valid']
    valid_counts = Counter(v['split'] for group in repeated for v in group)
    duplicates[mode] = dict(duplicate_groups=repeated, repeated_image_counts=dict(valid_counts),
                            validation_images_matching_source_train=len(train_overlap))
audit = dict(status='passed', images=60, annotations=474, evaluated_categories=8,
             model_network_output_categories=10, conversion_checked_boxes=474,
             conversion_reference='Pinned Ultralytics 8.3.228 segments2boxes',
             max_conversion_absolute_error_pixels=maximum_error,
             source_integrity_files=len(manifest['files']),
             timing_sum_verified=True, prediction_hash_verified=True,
             source_split_duplicate_audit=duplicates,
             limitation='Source version validation split; publisher combined training membership was not released.')
write_json(run / 'delivery_audit.json', audit)
print(json.dumps(dict(status='passed', metrics=metrics['metrics'], timing=record['timing'],
                     duplicate_validation_train_counts={k:v['validation_images_matching_source_train']
                                                       for k,v in duplicates.items()}), indent=2))
