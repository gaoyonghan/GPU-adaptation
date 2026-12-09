"""Repeat M48 through NVIDIA's define_model entry; COCO scoring is explicit project glue."""
import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image

from hashlib import file_digest
from unittest.mock import patch

from npu_runtime import ForwardTiming, initialize, install_nms

MODEL = Path(__file__).resolve().parents[2] / "weights/nvidia/nemotron-graphic-elements-v1"
WEIGHT = MODEL / "nemotron_graphic_elements_v1/weights.pth"
REV = "4a76546bb1bb4cbab3401361c91cf01706321805"
LABELS = ["chart_title", "x_title", "y_title", "xlabel", "ylabel", "other",
          "legend_label", "legend_title", "mark_label", "value_label"]


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)


def preflight(data, limit):
    current = dict(
        weight_sha256=sha(MODEL/'nemotron_graphic_elements_v1/weights.pth'),
        annotation_sha256=sha(data/'annotations_native10.json'),
        source_manifest_sha256=sha(data/'source_manifest.json'),
        native_source_sha256={str(p.relative_to(MODEL)): sha(p)
                              for p in sorted((MODEL/'nemotron_graphic_elements_v1').rglob('*.py'))},
    )
    annotation = json.loads((data/'annotations_native10.json').read_text())
    manifest = json.loads((data/'source_manifest.json').read_text())
    assert len(annotation['images']) == 560 and len(annotation['annotations']) == 11520
    assert [c['name'] for c in sorted(annotation['categories'],key=lambda c:c['id'])] == LABELS
    assert len({i['id'] for i in annotation['images']}) == 560
    checks = {i['file_name']:i for i in manifest['image_checks']}
    current['image_sha256'] = {}
    for info in annotation['images'][:limit or None]:
        path = data/'images'/info['file_name']
        actual = sha(path)
        assert actual == checks[info['file_name']]['sha256']
        current['image_sha256'][info['id']] = actual
        with Image.open(path) as im:
            assert im.size == (info['width'],info['height'])
            im.verify()
    print(f'ChartInfo: {len(current["image_sha256"])} selected image hashes verified', flush=True)
    return annotation, current


def factory(device, timing):
    from npu_runtime import use_cpu_postprocess

    sys.path.insert(0, str(MODEL))
    from nemotron_graphic_elements_v1 import model as native
    from nemotron_graphic_elements_v1.graphic_element_v1 import Exp

    config = Exp()
    config.device = device
    detector = config.get_model()
    checkpoint = torch.load(WEIGHT, map_location="cpu", weights_only=False)
    detector.load_state_dict(checkpoint["model"], strict=True)
    model = native.YoloXWrapper(detector, config).eval().to(device)
    use_cpu_postprocess(native)
    timing.attach(detector)
    assert model.labels == LABELS and model.normalize_boxes
    assert model.img_size == (1024,1024) and model.conf_thresh == .01 and model.iou_thresh == .25
    assert model.threshold == .1 and model.class_agnostic
    return model


def execute(args):
    device = initialize()
    library = install_nms()
    timing = ForwardTiming()
    data = args.dataset_root / "supplemental_20260905/model48"
    annotation, current = preflight(data, args.max_images)
    model = factory(device, timing)
    if next(model.parameters()).device != device:
        raise RuntimeError("Model is not on musa:0")
    from nemotron_graphic_elements_v1.utils import postprocess_preds_graphic_element
    images = annotation['images'][:args.max_images] if args.max_images else annotation['images']
    ids = {i['id'] for i in images}
    selected = {**annotation,'images':images,'annotations':[a for a in annotation['annotations'] if a['image_id'] in ids]}
    run = args.output_root
    run.mkdir(parents=True)
    versions = {n: version(n) for n in ["torch", "torch-musa", "torchvision", "numpy", "Pillow", "pycocotools", "huggingface-hub"]}
    write(run/"protocol.json", dict(current, sequence=48, source_revision=REV, software=versions,
        device=str(device), dtype="float32", batch_size=1, input_size=list(model.img_size),
        conf=model.conf_thresh, nms_iou=model.iou_thresh, postprocess_threshold=model.threshold,
        class_agnostic_nms=model.class_agnostic, official_comparable=False))
    status = dict(sequence=48,state='running',completed_images=0,total_images=len(images))
    write(run/'status.json',status)
    records = []
    try:
        with (run/'predictions.jsonl').open('w') as f:
            for index,info in enumerate(images,1):
                with Image.open(data/'images'/info['file_name']) as opened: image = np.asarray(opened.convert('RGB')).copy()
                with torch.inference_mode():
                    inputs = model.preprocess(image)
                    if inputs.device != device or inputs.dtype != torch.float32:
                        raise RuntimeError("Unexpected input device or dtype")
                    raw = model(inputs, image.shape)[0]
                    boxes, labels, scores = postprocess_preds_graphic_element(raw,model.threshold,model.labels)
                boxes *= np.array([info['width'],info['height'],info['width'],info['height']])
                detections = []
                for box,label,confidence in zip(boxes,labels,scores):
                    x1,y1,x2,y2 = map(float,box); label=int(label); confidence=float(confidence)
                    assert all(math.isfinite(v) for v in [x1,y1,x2,y2,confidence]) and 0<=label<10 and 0<=confidence<=1
                    assert x2>x1 and y2>y1
                    detections.append(dict(image_id=info['id'],category_id=label+1,native_class_id=label,
                        class_name=model.labels[label],bbox=[x1,y1,x2-x1,y2-y1],score=confidence))
                row = dict(image_id=info['id'],file_name=info['file_name'],detections=detections)
                f.write(json.dumps(row,allow_nan=False)+'\n'); f.flush(); records.append(row)
                status['completed_images'] = index
                if index==1 or index%50==0 or index==len(images): print(f'48号 {index}/{len(images)}',flush=True)
        assert len(records)==len(ids) and {r['image_id'] for r in records}==ids
        write(run/'annotation.json', selected)
        write(run/'expected_ids.json', [row['image_id'] for row in records])
        write(run/'predictions.json', [item for row in records for item in row['detections']])
        timing.save(run)
        status.update(state='smoke_complete' if args.max_images else 'complete', predictions_sha256=sha(run/'predictions.jsonl'))
        print(f'48号原生入口复跑完成：{run}',flush=True)
    except BaseException as exc:
        status.update(state='failed',error=repr(exc)); raise
    finally: write(run/'status.json',status)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["musa:0"], default="musa:0")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-images", type=int, default=10)
    args = parser.parse_args()
    if args.max_images < 0:
        parser.error("--max-images must be nonnegative")
    execute(args)
