#!/usr/bin/env python3
"""Read the completed A100 result without replacing its measured values."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parent
LATEST = ROOT/'results/latest_a100_result.txt'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT/'results'):
        raise ValueError('The result must be inside this package results directory.')
    metrics = json.loads((path/'metrics.json').read_text())
    inputs = json.loads((path/'input_manifest.json').read_text())
    reference = json.loads((ROOT/'reference/s5000/metrics.json').read_text())
    reference_inputs = json.loads((ROOT/'reference/s5000/input_manifest.json').read_text())
    if metrics['mode'] != 'full_validation' or metrics['device']['requested'] != 'cuda:0' or 'A100' not in metrics['device']['name'].upper():
        raise ValueError('This is not a complete A100 CUDA evaluation.')
    if metrics['timing']['actual_timed_images'] != 5000 or inputs != reference_inputs:
        raise ValueError('Actual timed inputs differ from the 5000 S5000 inputs.')
    for name, key in [('run_blazeface.py', 'script_sha256'), ('blazeface_runtime.py', 'runtime_script_sha256')]:
        if metrics[key] != reference[key] or metrics[key] != sha(ROOT/name):
            raise ValueError('Measured evaluation code differs from the S5000 reference.')
    if metrics['dataset'] != reference['dataset'] or metrics['math_settings']['dtype'] != 'float32' or any(metrics['math_settings']['after'].values()):
        raise ValueError('Dataset or FP32/TF32 protocol differs from the S5000 reference.')
    with (path/'forward_timings.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 5000 or {int(row['image_id']) for row in rows} != {image['image_id'] for image in inputs['images']}:
        raise ValueError('Per-image timing records do not cover the actual inputs.')
    values = [float(row['forward_seconds']) for row in rows]
    total = math.fsum(values)
    if not all(math.isfinite(value) and value > 0 for value in values):
        raise ValueError('Invalid real forward timings.')
    if not math.isclose(total, metrics['timing']['total_forward_seconds'], rel_tol=1e-12):
        raise ValueError('Forward timing sum differs from measured result.')
    if not math.isclose(total/5000*1000, metrics['timing']['average_forward_ms_per_image'], rel_tol=1e-12):
        raise ValueError('Average forward timing formula differs.')
    for key in ['ap', 'ap50']:
        if not math.isfinite(metrics['coco_metrics'][key]) or not 0 <= metrics['coco_metrics'][key] <= 1:
            raise ValueError('Invalid measured AP value.')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', type=Path)
    args = parser.parse_args()
    path = args.record if args.record else ROOT/LATEST.read_text().strip()
    path = validate(path)
    if args.record:
        LATEST.write_text(path.relative_to(ROOT).as_posix()+'\n')
        print('Latest completed A100 result recorded. View again: .venv/bin/python report_a100.py')
    else:
        print((path/'summary.txt').read_text(), end='')


if __name__ == '__main__':
    main()
