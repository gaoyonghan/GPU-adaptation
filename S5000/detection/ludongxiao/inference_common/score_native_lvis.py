"""Score the recorded S5000 predictions with the metric reported for each LVIS model."""
from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

import numpy as np
from lvis import LVIS, LVISEval, LVISResults

LVIS_ARCHIVE = Path('/mnt/afs/lijianxu/dataset/lvis_v1_val/lvis_v1_val.json.zip')


def file_hash(file):
    digest = hashlib.sha256()
    with file.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fixed_ap_predictions(file):
    grouped = defaultdict(list)
    for detection in json.loads(file.read_bytes()):
        grouped[detection['category_id']].append(detection)
    return [detection for boxes in grouped.values()
            for detection in sorted(boxes, key=lambda box: box['score'], reverse=True)[:10000]]


def score(run, name):
    if 'float' not in np.__dict__:
        np.float = float
    if name == 'jameslahm--yoloe':
        prediction, = run.glob('**/predictions.mt.json')
        annotation = prediction.parent / 'annotations.coco.json'
        ground_truth = LVIS(str(annotation))
        results = LVISResults(ground_truth, fixed_ap_predictions(prediction), max_dets=-1)
        evaluator = LVISEval(ground_truth, results, iou_type='bbox')
        evaluator.params.max_dets = -1
        method = 'LVIS Fixed AP'
        expected = 4809
    else:
        pattern = '**/predictions_validation.json' if name == 'google--owlvit-large-patch14' else 'm0*/owl*/predictions.json'
        prediction, = run.glob(pattern)
        with tempfile.TemporaryDirectory(dir=run) as directory:
            annotation = Path(directory) / 'lvis_v1_val.json'
            with ZipFile(LVIS_ARCHIVE) as archive, archive.open(annotation.name) as source, annotation.open('wb') as target:
                shutil.copyfileobj(source, target)
            ground_truth = LVIS(str(annotation))
        results = LVISResults(ground_truth, str(prediction), max_dets=300)
        evaluator = LVISEval(ground_truth, results, iou_type='bbox')
        method = 'LVIS v1'
        expected = 19809
    if len(ground_truth.imgs) != expected:
        raise ValueError(f'{name}: the LVIS annotations do not match the intended {expected} images')
    evaluator.run()
    evaluator.print_results()
    scores = {key: float(value) for key, value in evaluator.get_results().items()}
    document = {'model': name, 'scorer': method, 'completed_images': expected, 'metrics': scores,
                'predictions': str(prediction), 'predictions_sha256': file_hash(prediction)}
    temporary = run / 'native_lvis_metrics.json.tmp'
    temporary.write_text(json.dumps(document, indent=2) + '\n')
    temporary.replace(run / 'native_lvis_metrics.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('model')
    args = parser.parse_args()
    score(args.run, args.model)
