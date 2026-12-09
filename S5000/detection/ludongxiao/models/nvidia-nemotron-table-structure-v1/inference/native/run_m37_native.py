"""Official NVIDIA inference entry on the frozen 1000-image public benchmark.

Only checkpoint path resolution, batch orchestration and COCO scoring are ours.
The model card does not publish a complete official benchmark evaluator.
"""
import argparse
import hashlib
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1] / "weights/nvidia/nemotron-table-structure-v1"
WEIGHT = MODEL / 'nemotron_table_structure_v1/weights.pth'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def preflight(data, limit):
    from PIL import Image
    annotation = json.loads((data / 'annotations.json').read_text())
    annotation.setdefault('info', {})
    annotation.setdefault('licenses', [])
    sources = {str(p.relative_to(WEIGHT.parent)): file_hash(p) for p in WEIGHT.parent.rglob('*.py')}
    ids = [im['id'] for im in annotation['images']]
    assert len(ids) == len(set(ids)) == 1000
    assert annotation['categories'] == [dict(id=1, name='cell'), dict(id=2, name='row'), dict(id=3, name='column')]
    counts = Counter(ann['category_id'] for ann in annotation['annotations'])
    assert counts == {1: 63766, 2: 12947, 3: 5416}
    image_ids = set(ids)
    assert all(a['image_id'] in image_ids for a in annotation['annotations'])
    images = []
    for im in annotation['images'][:limit or None]:
        path = data / 'images' / im['file_name']
        with Image.open(path) as image:
            assert image.size == (im['width'], im['height']), str(path)
            image.verify()
        images.append(dict(image_id=im['id'], path=str(path), sha256=file_hash(path)))
    audit = dict(sequence=37, model_id='nvidia/nemotron-table-structure-v1', weight_sha256=file_hash(WEIGHT),
                 dataset_relation='public_replacement', official_comparable=False,
                 annotation_sha256=digest(annotation), source=json.loads((data / 'source.json').read_text()),
                 source_manifest_sha256=file_hash(data / 'source.json'), image_files=images,
                 native_source_sha256=sources, images=1000, instances_per_class=dict(counts),
                 entrypoint='define_model -> model.preprocess -> model(x, img.shape) -> postprocess_preds_table_structure',
                 entrypoint_adjustment='Resolve the exact HF checkpoint request to its configured local file; no model/config/source edits.',
                 evaluator='pycocotools COCOeval bbox, IoU .50:.05:.95, maxDets=[1,10,100]; project scoring wrapper, NOT NVIDIA official evaluation code',
                 dataset_note='Same fixed 1000 of 93834 PubTables test images; cell boxes derived from GT structures. Not original Azure/Digital Corpora evaluation.',
                 model_card_reference=dict(cell_AP=58.365, row_AP=76.992, column_AP=85.293),
                 reference_url='https://huggingface.co/nvidia/nemotron-table-structure-v1',
                 software={n: version(n) for n in ['torch', 'torchvision', 'numpy', 'Pillow', 'pandas', 'matplotlib', 'huggingface-hub', 'pycocotools']},
                 project_source_sha256={Path(__file__).name: file_hash(Path(__file__))})
    return annotation, audit


def load_model(device, timing):
    import torch
    from npu_runtime import use_cpu_postprocess

    sys.path.insert(0, str(MODEL))
    from nemotron_table_structure_v1 import model as native
    from nemotron_table_structure_v1.table_structure_v1 import Exp

    config = Exp()
    config.device = device
    detector = config.get_model()
    checkpoint = torch.load(WEIGHT, map_location="cpu", weights_only=False)
    detector.load_state_dict(checkpoint["model"], strict=True)
    model = native.YoloXWrapper(detector, config).eval().to(device)
    use_cpu_postprocess(native)
    timing.attach(detector)
    assert model.labels == ['border', 'cell', 'row', 'column', 'header']
    assert tuple(model.img_size) == (1024, 1024) and model.normalize_boxes
    assert (model.conf_thresh, model.iou_thresh, model.threshold) == (.01, .25, .05)
    assert not model.class_agnostic and not model.training
    return model


def to_coco(image_id, boxes, labels, scores, width, height):
    import numpy as np
    assert len(boxes) == len(labels) == len(scores)
    assert np.isfinite(boxes).all() and np.isfinite(scores).all()
    pixel_boxes = boxes.copy()
    pixel_boxes *= np.array([width, height, width, height])  # Same arithmetic as v2.
    detections = []
    for box, pixel_box, label, score in zip(boxes, pixel_boxes, labels, scores):
        assert int(label) == label and int(label) in range(5)
        assert 0 <= float(score) <= 1
        if int(label) not in [1, 2, 3]:  # NVIDIA marks border/header as unused.
            continue
        x1, y1, x2, y2 = [float(v) for v in box]
        assert 0 <= x1 <= x2 <= 1.000001 and 0 <= y1 <= y2 <= 1.000001
        x1, y1, x2, y2 = [float(v) for v in pixel_box]
        detections.append(dict(image_id=image_id, category_id=int(label), score=float(score),
                               bbox=[x1, y1, x2-x1, y2-y1]))
    return detections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["musa:0"], default="musa:0")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-images", type=int, default=10)
    args = parser.parse_args()
    if args.max_images < 0:
        parser.error("--max-images must be nonnegative")
    import numpy as np
    import torch
    from PIL import Image
    from npu_runtime import ForwardTiming, initialize, install_nms
    initialize()
    library = install_nms()
    timing = ForwardTiming()
    data = args.dataset_root / "prepared/pubtables_structure_1000"
    annotation, audit = preflight(data, args.max_images)
    run = args.output_root
    run.mkdir(parents=True)
    audit.update(device=args.device, dtype="float32", batch=1,
                 conf=.01, nms_iou=.25, postprocess_threshold=.05, class_agnostic_nms=False,
                 input_size=[1024, 1024], prediction_limit="official code, no additional cap")
    write(run / 'protocol.json', audit)
    state = dict(state='running', full_dataset=not bool(args.max_images), protocol_fingerprint=digest(audit))
    write(run / 'status.json', state)
    try:
        model = load_model(args.device, timing)
        from nemotron_table_structure_v1 import postprocess_preds_table_structure
        selected = annotation['images'][:args.max_images] if args.max_images else annotation['images']
        # Publish GT for exactly the completed run scope, including empty predictions.
        write(run / 'annotation.json', annotation)
        predictions, seen = [], []
        with (run / 'native_predictions.jsonl').open('w') as stream:
            for info in selected:
                with Image.open(data / 'images' / info['file_name']) as image:
                    array = np.array(image.convert('RGB'))
                with torch.inference_mode():
                    inputs = model.preprocess(array)
                    if str(inputs.device) != args.device or inputs.dtype != torch.float32:
                        raise RuntimeError(f"Unexpected model input {inputs.device}, {inputs.dtype}")
                    preds = model(inputs, array.shape)[0]
                boxes, labels, scores = postprocess_preds_table_structure(preds, model.threshold, model.labels)
                stream.write(json.dumps(dict(image_id=info['id'], normalized_xyxy=boxes.tolist(),
                                              labels=labels.tolist(), scores=scores.tolist()), allow_nan=False) + '\n')
                stream.flush()
                predictions.extend(to_coco(info['id'], boxes, labels, scores, info['width'], info['height']))
                seen.append(info['id'])
                if len(seen) == 1 or len(seen) % 50 == 0 or len(seen) == len(selected):
                    print(f'M37: {len(seen)}/{len(selected)} images', flush=True)
        assert seen == [i['id'] for i in selected] and len(seen) == len(set(seen))
        write(run / 'expected_ids.json', seen)
        timing.save(run)
        write(run / 'predictions.json', predictions)
        state.update(state='smoke_complete' if args.max_images else 'complete', completed_images=len(seen))
        print(f'M37 completed: {run}', flush=True)
    except BaseException as exc:
        state.update(state='failed', error=repr(exc))
        raise
    finally:
        write(run / 'status.json', state)


if __name__ == '__main__':
    main()
