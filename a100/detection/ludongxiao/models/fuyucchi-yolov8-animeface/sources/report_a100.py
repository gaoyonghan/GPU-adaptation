#!/usr/bin/env python3
"""Read a complete actual A100 result without replacing measured metric values."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math

ROOT=Path(__file__).resolve().parent
SPEC=json.loads((ROOT/'transfer_spec.json').read_text())
LATEST=ROOT/'results/latest_a100_result.txt'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(path):
    path=Path(path).resolve()
    if not path.is_relative_to(ROOT/'results'):raise ValueError('Result path is outside this package.')
    metrics=json.loads((path/'metrics.json').read_text());inputs=json.loads((path/'input_manifest.json').read_text())
    ref=json.loads((ROOT/'reference/s5000/metrics.json').read_text());ref_inputs=json.loads((ROOT/'reference/s5000/input_manifest.json').read_text())
    n=SPEC['validation_images']
    if metrics['model']!=SPEC['model'] or metrics['mode']!='full_validation' or metrics['device']['requested']!='cuda:0' or 'A100' not in metrics['device']['name'].upper():
        raise ValueError('This is not a complete actual A100 result for this model.')
    if inputs!=ref_inputs or metrics['timing']['actual_timed_images']!=n:raise ValueError('Actual images differ from the complete S5000 inputs.')
    for name,key in [(SPEC['evaluator'],'script_sha256'),(SPEC['runtime'],'runtime_script_sha256'),(SPEC['model_path'],'model_sha256')]:
        if metrics[key]!=ref[key] or metrics[key]!=sha(ROOT/name):raise ValueError('Measured weights/code differ from S5000.')
    if metrics['dataset']!=ref['dataset'] or metrics['math_settings']['dtype']!='float32' or any(metrics['math_settings']['after'].values()):
        raise ValueError('Dataset or precision policy differs.')
    if metrics['software']['ultralytics']!=SPEC['checkpoint_version'] or metrics['parameters']['input_shape']!=SPEC['input_shape']:
        raise ValueError('Original model version or input size differs.')
    for key in ['batch_size','preprocessing','confidence_threshold','iou_threshold','max_detections','nms']:
        if metrics['parameters'][key]!=ref['parameters'][key]:raise ValueError('Prediction protocol differs: '+key)
    timing=metrics['timing']
    if not timing['synchronize_before_and_after_forward'] or timing['warmup_iterations']!=20:raise ValueError('GPU timing scope differs.')
    with (path/'forward_timings.csv').open(newline='') as stream:rows=list(csv.DictReader(stream))
    if len(rows)!=n or {int(row['image_id']) for row in rows}!={item['image_id'] for item in inputs['images']}:
        raise ValueError('Timing records do not cover the actual images.')
    values=[float(row['forward_seconds']) for row in rows];total=math.fsum(values)
    if not all(math.isfinite(v) and v>0 for v in values) or not math.isclose(total,timing['total_forward_seconds'],rel_tol=1e-12) or not math.isclose(total/n*1000,timing['average_forward_ms_per_image'],rel_tol=1e-12):
        raise ValueError('Actual forward time sum/average differs.')
    for key in ['ap','ap50']:
        if not math.isfinite(metrics['coco_metrics'][key]) or not 0<=metrics['coco_metrics'][key]<=1:raise ValueError('Invalid measured AP value.')
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--record',type=Path);args=parser.parse_args()
    path=validate(args.record if args.record else ROOT/LATEST.read_text().strip())
    if args.record:
        LATEST.write_text(path.relative_to(ROOT).as_posix()+'\n')
        print('Latest completed A100 result recorded. View again: .venv/bin/python report_a100.py')
    else:print((path/'summary.txt').read_text(),end='')


if __name__=='__main__':main()
