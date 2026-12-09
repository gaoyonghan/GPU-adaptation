#!/usr/bin/env python3
"""Evaluate publisher-cited source datasets separately with the shared scorer."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[3]
sys.path.insert(0, str(ROOT / 'inference'))
from runner import python_environment


def main():
    if os.environ.get('DETECTION_ENV_READY') != str(ROOT):
        python_environment(ROOT, PROJECT)
    from coco_output import read_json, write_json, sha256, publish
    from original_adapter import load
    import torch
    import torch_musa
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=PROJECT / 'dataset/roboflow-football-players-detection-v1')
    parser.add_argument('--splits', nargs='+', choices=['valid', 'test'], default=['valid'])
    parser.add_argument('--device', default='musa:0')
    parser.add_argument('--output-dir', type=Path, help='New run directory under this model result directory')
    parser.add_argument('--limit', type=int, help='Maximum images per split for a smoke run')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if not args.device.startswith('musa:'):
        parser.error('This S5000 benchmark requires a MUSA device')
    dataset_root = args.dataset_root.resolve(strict=True)
    source_manifest = read_json(dataset_root / 'dataset_manifest.json')
    index = dict(fallback_coco2017=source_manifest['fallback_coco2017'], datasets=[dict(
        id=source_manifest['id'], manifest='dataset_manifest.json',
        manifest_sha256=sha256(dataset_root / 'dataset_manifest.json'))])
    if index['fallback_coco2017'] or not index['datasets']:
        raise ValueError('At least one original source export must be prepared')
    evaluator = PROJECT / 'detection/evaluate.py'
    evaluator_hash = '0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10'
    if sha256(evaluator) != evaluator_hash:
        raise ValueError('Shared evaluator changed')
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision('highest')
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    if not torch.musa.is_available():
        raise RuntimeError('MUSA unavailable')
    device = torch.device(args.device)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    group = ROOT / 'result' / ('original_football_' + stamp)
    if args.output_dir:
        group = args.output_dir.resolve()
        if (ROOT / 'result').resolve() not in group.parents:
            parser.error('--output-dir must be below the model result directory')
    group.mkdir()
    status = dict(state='running', model='uisikdag/yolo-v8-football-players-detection',
                  run_dir=str(group), physical_gpu=os.environ.get('MUSA_VISIBLE_DEVICES'), runs=[])
    write_json(group / 'pipeline_status.json', status)
    try:
        for item in index['datasets']:
            folder = dataset_root
            manifest_path = dataset_root / item['manifest']
            if sha256(manifest_path) != item['manifest_sha256']:
                raise ValueError('Dataset manifest changed')
            manifest = read_json(manifest_path)
            for entry in manifest['files']:
                path = (folder / entry['path']).resolve(strict=True)
                if not path.is_relative_to(folder) or sha256(path) != entry['sha256']:
                    raise ValueError('Original source file differs: ' + str(path))
            for split in args.splits:
                if split not in manifest['splits']:
                    raise ValueError(f'Missing original split {item["id"]}/{split}')
                spec = manifest['splits'][split]
                annotation_path = folder / spec['annotations']
                if sha256(annotation_path) != spec['annotations_sha256']:
                    raise ValueError('Prepared annotations changed')
                gt = read_json(annotation_path)
                images = gt['images']
                if len(images) != spec['images'] or len({im['id'] for im in images}) != len(images):
                    raise ValueError('Invalid source coverage')
                if args.limit is not None:
                    images = images[:args.limit]
                    selected = {im['id'] for im in images}
                    gt = dict(gt, images=images, annotations=[
                        item for item in gt['annotations'] if item['image_id'] in selected
                    ])
                image_root = folder / spec['images_dir']
                run = group / (item['id'] + '_' + split)
                run.mkdir()
                model, classes, prepare, decode = load(ROOT, device, gt['categories'], run)
                cases = []
                with tempfile.TemporaryDirectory(prefix='.cpu-reference-', dir=group) as tmp:
                    cpu, _, _, _ = load(ROOT, torch.device('cpu'), gt['categories'], Path(tmp))
                    with torch.inference_mode():
                        for im in images[:3]:
                            tensor, _ = prepare(image_root / im['file_name'])
                            expected = cpu(tensor)[0].detach().cpu()
                            actual = model(tensor.to(device))[0].detach().cpu()
                            torch.musa.synchronize(device)
                            if not torch.isfinite(expected).all() or not torch.isfinite(actual).all():
                                raise ValueError('Non-finite runtime validation output')
                            torch.testing.assert_close(actual[:, :4], expected[:, :4], atol=1e-3, rtol=1e-4)
                            torch.testing.assert_close(actual[:, 4:], expected[:, 4:], atol=1e-4, rtol=1e-3)
                            cases.append(dict(image_id=im['id'], image_sha256=sha256(image_root / im['file_name']),
                                bbox_max_absolute_difference=float((actual[:, :4] - expected[:, :4]).abs().max()),
                                score_max_absolute_difference=float((actual[:, 4:] - expected[:, 4:]).abs().max())))
                    del cpu
                write_json(run / 'runtime_validation.json', dict(status='passed', cases=cases,
                    scope='Three real images of this source/split; raw original four-class FP32 output',
                    bbox_tolerance=dict(atol=1e-3, rtol=1e-4), score_tolerance=dict(atol=1e-4, rtol=1e-3)))
                durations, predictions = [], []
                with (run / 'forward_timings.csv').open('w', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['image_id', 'file_name', 'forward_seconds'])
                    with torch.inference_mode():
                        for i, im in enumerate(images):
                            path = (image_root / im['file_name']).resolve(strict=True)
                            if not path.is_relative_to(image_root.resolve()):
                                raise ValueError('Unsafe source image path')
                            tensor, transform = prepare(path)
                            tensor = tensor.to(device)
                            if i == 0:
                                for _ in range(20):
                                    model(tensor)
                            torch.musa.synchronize(device)
                            started = time.perf_counter()
                            raw = model(tensor)
                            torch.musa.synchronize(device)
                            elapsed = time.perf_counter() - started
                            durations.append(elapsed)
                            writer.writerow([im['id'], im['file_name'], elapsed])
                            for category, corners, score in decode(raw, transform, im):
                                x1, y1, x2, y2 = map(float, corners)
                                score = float(score)
                                if not all(math.isfinite(x) for x in [x1, y1, x2, y2, score]):
                                    raise ValueError('Non-finite prediction')
                                if x2 > x1 and y2 > y1:
                                    predictions.append(dict(image_id=im['id'], category_id=category,
                                        bbox=[x1, y1, x2-x1, y2-y1], score=score))
                            if i == 0 or (i+1) % 50 == 0 or i+1 == len(images):
                                print(item['id'], split, i+1, '/', len(images), flush=True)
                            del raw, tensor
                write_json(run / 'predictions.json', predictions)
                total = math.fsum(durations)
                record = dict(schema='coco-bbox-inference/v1', model=status['model'],
                    dataset=item['id'] + '_' + split, scope='subset' if args.limit else 'full', device=str(device),
                    source_manifest_sha256=sha256(manifest_path), annotations_sha256=sha256(annotation_path),
                    predictions_sha256=sha256(run / 'predictions.json'), categories=gt['categories'],
                    completed_image_ids=[im['id'] for im in images], prediction_count=len(predictions),
                    math_settings=dict(dtype='float32', batch_size=1, tf32=False),
                    timing=dict(warmup_iterations=20, total_forward_seconds=total,
                        actual_timed_images=len(durations), average_forward_ms_per_image=1000*total/len(durations),
                        scope='Synchronized original network including Detect/DFL; excludes read/preprocess/transfers/NMS/save'))
                write_json(run / 'run.json', record)
                publish(run, record, gt, annotation_path)
                protocol_path = run / 'standardized_detection/protocol.json'
                protocol = read_json(protocol_path)
                protocol['dataset'].update(category_scope='All categories annotated in this original source export',
                    ground_truth='original_source_yolo_converted_to_coco', source_url=manifest['source_url'],
                    original_split=split)
                write_json(protocol_path, protocol)
                snapshot = run / 'evaluation_sources'
                snapshot.mkdir()
                for path in [ROOT/'inference_original.py', ROOT/'inference/original_adapter.py',
                             ROOT/'inference/adapter.py', ROOT/'inference/coco_output.py',
                             ROOT/'sources/prepare_original_dataset.py', evaluator, manifest_path]:
                    dest = snapshot / (path.name if path == evaluator or path == manifest_path else path.relative_to(ROOT))
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, dest)
                write_json(snapshot / 'source_sha256.json', {p.relative_to(snapshot).as_posix():sha256(p)
                    for p in sorted(snapshot.rglob('*')) if p.is_file()})
                subprocess.run([sys.executable, '-u', str(evaluator), '--run-dir', str(run)], check=True)
                if sha256(evaluator) != evaluator_hash:
                    raise ValueError('Shared evaluator changed during run')
                status['runs'].append(dict(dataset=record['dataset'], run_dir=str(run), images=len(images),
                                          average_forward_ms_per_image=record['timing']['average_forward_ms_per_image']))
                write_json(group / 'pipeline_status.json', status)
                del model
                torch.musa.empty_cache()
        status.update(state='completed', finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(group / 'pipeline_status.json', status)
        if args.output_dir is None and args.limit is None:
            write_json(ROOT / 'result/latest_original_run.json', status)
            write_json(ROOT / 'result/latest_run.json', status)
        print('ORIGINAL_SOURCES_COMPLETED', group, flush=True)
    except BaseException as exc:
        status.update(state='failed', error=str(exc))
        write_json(group / 'pipeline_status.json', status)
        raise


if __name__ == '__main__':
    main()
