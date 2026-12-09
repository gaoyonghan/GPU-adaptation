#!/usr/bin/env python3
"""Infer keremberke/yolov5m-smoke and audit full real-image COCO AP and forward time."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import platform
import shlex
import sys
import time
import traceback
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path, PurePosixPath, PureWindowsPath

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
SIDE, WARMUP, MAX_NMS = 640, 20, 30000
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
MODEL_ID = 'keremberke/yolov5m-smoke'


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.log.write(text)
        self.log.flush()
        return self.stream.write(text)

    def flush(self):
        self.log.flush()
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def preprocess(path):
    """YOLOv5 letterbox: square640, color114, auto=False, scaleup=True."""
    # imdecode supports non-ASCII filenames without platform-specific imread behavior.
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3 or min(image.shape[:2]) <= 0:
        raise ValueError(f'Cannot decode a valid color image: {path}')
    height, width = image.shape[:2]
    ratio = min(SIDE / height, SIDE / width)
    resized = (int(round(width * ratio)), int(round(height * ratio)))
    dw, dh = (SIDE - resized[0]) / 2, (SIDE - resized[1]) / 2
    if (width, height) != resized:
        image = cv2.resize(image, resized, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    image = cv2.copyMakeBorder(image, top, bottom, left, right,
                               cv2.BORDER_CONSTANT, value=(114, 114, 114))
    if image.shape != (SIDE, SIDE, 3):
        raise ValueError(f'Unexpected letterbox output shape: {image.shape}')
    # OpenCV BGR -> RGB, NHWC -> NCHW, uint8 -> FP32 /255 exactly once.
    array = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    array /= np.float32(255.0)
    return array, {'width': width, 'height': height, 'ratio': ratio,
                   'pad_left': dw, 'pad_top': dh,
                   'border_left': left, 'border_top': top,
                   'resized_width': resized[0], 'resized_height': resized[1]}


def nms(boxes, scores, threshold):
    order = np.argsort(-scores, kind='stable')
    areas = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    keep = []
    while order.size:
        index = int(order[0])
        keep.append(index)
        rest = order[1:]
        if not rest.size:
            break
        wh = np.maximum(0, np.minimum(boxes[index, 2:], boxes[rest, 2:])
                        - np.maximum(boxes[index, :2], boxes[rest, :2]))
        intersection = wh[:, 0] * wh[:, 1]
        union = areas[index] + areas[rest] - intersection
        overlap = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        order = rest[overlap <= threshold]
    return keep


def postprocess(raw, transform, conf_threshold, iou_threshold, maximum):
    """The original Detect head already sigmoid/xywh-decodes; multiply obj*class once."""
    if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[2] != 6:
        raise ValueError(f'Expected single-class decoded YOLOv5 [1,N,6], got {raw.shape}')
    if not np.isfinite(raw).all():
        raise ValueError('Nonfinite model output cannot be silently discarded.')
    prediction = raw[0]
    if np.any(prediction[:, 2:4] < 0):
        raise ValueError('Decoded width/height must be nonnegative.')
    if np.any(prediction[:, 4:6] < 0) or np.any(prediction[:, 4:6] > 1):
        raise ValueError('Expected sigmoid objectness/class probabilities in [0,1].')
    scores = prediction[:, 4] * prediction[:, 5]
    selected = np.flatnonzero(scores > conf_threshold)
    if not selected.size:
        return []
    selected = selected[np.argsort(-scores[selected], kind='stable')[:MAX_NMS]]
    scores = scores[selected]
    centers = prediction[selected, :4]
    boxes = np.concatenate((centers[:, :2] - centers[:, 2:] / 2,
                            centers[:, :2] + centers[:, 2:] / 2), axis=1)
    # There is exactly one class; class-aware NMS is therefore one NMS group.
    kept = nms(boxes, scores, iou_threshold)[:maximum]
    detections = []
    for index in kept:
        box = boxes[index].copy()
        box[[0, 2]] = (box[[0, 2]] - np.float32(transform['pad_left'])) / np.float32(transform['ratio'])
        box[[1, 3]] = (box[[1, 3]] - np.float32(transform['pad_top'])) / np.float32(transform['ratio'])
        box[[0, 2]] = np.clip(box[[0, 2]], 0, transform['width'])
        box[[1, 3]] = np.clip(box[[1, 3]], 0, transform['height'])
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        detections.append({'class_index': 0, 'score': float(scores[index]), 'bbox_xyxy': box.tolist()})
    return detections


def _annotation_path(images_dir, name):
    if not isinstance(name, str) or not name:
        raise ValueError('COCO image file_name must be a nonempty relative path.')
    relative = PurePosixPath(name.replace('\\', '/'))
    if relative.is_absolute() or PureWindowsPath(name).drive or '..' in relative.parts:
        raise ValueError(f'Unsafe COCO file_name: {name}')
    path = (images_dir / relative).resolve()
    if not path.is_relative_to(images_dir.resolve()):
        raise ValueError(f'Image resolves outside its input directory: {name}')
    if not path.is_file():
        raise FileNotFoundError(f'Annotated image is missing; images cannot be skipped: {path}')
    return path


def inputs(args):
    if args.source:
        if not args.source.is_file():
            raise FileNotFoundError(args.source)
        return [{'id': 0, 'file_name': args.source.name, 'path': args.source.resolve()}], None, None
    annotation = json.loads(args.annotations.read_text(encoding='utf-8'))
    images = sorted(annotation['images'], key=lambda item: item['id'])
    categories = sorted(annotation['categories'], key=lambda item: item['id'])
    if len(categories) != 1 or str(categories[0]['name']).strip().lower() != 'smoke':
        raise ValueError(f'Expected exactly the smoke category; got {categories}')
    if not images or len({item['id'] for item in images}) != len(images):
        raise ValueError('Annotation image IDs must be nonempty and unique.')
    filenames = [item['file_name'].replace('\\', '/') for item in images]
    if len(set(filenames)) != len(images):
        raise ValueError('Duplicate annotation image filenames.')
    image_ids = {item['id'] for item in images}
    annotations = annotation.get('annotations')
    if not isinstance(annotations, list):
        raise ValueError('Expected COCO annotations list.')
    if len({item['id'] for item in annotations}) != len(annotations):
        raise ValueError('Duplicate annotation IDs.')
    for item in annotations:
        if not isinstance(item['id'], int) or item['id'] <= 0:
            raise ValueError('COCO annotation IDs must be positive integers; ID 0 collides with COCOeval unmatched sentinel.')
        if item['image_id'] not in image_ids or item['category_id'] != categories[0]['id']:
            raise ValueError('Annotation references unknown image/category.')
        box = item.get('bbox')
        if not isinstance(box, list) or len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
            raise ValueError('Invalid annotation bounding box.')
        if box[2] <= 0 or box[3] <= 0:
            raise ValueError('Annotation width/height must be positive.')
    if args.limit is not None:
        if args.limit > len(images):
            raise ValueError('--limit exceeds the number of annotated images.')
        images = images[:args.limit]
    else:
        actual = {p.resolve() for p in args.images_dir.rglob('*')
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}
        expected = {_annotation_path(args.images_dir, item['file_name']) for item in images}
        if actual != expected:
            raise ValueError(f'Full validation image inventory differs from annotations: '
                             f'{len(actual)} actual, {len(expected)} annotated.')
    selected = [{**image, 'path': _annotation_path(args.images_dir, image['file_name'])} for image in images]
    return selected, categories, annotation


def save_preview(path, detections, output):
    with Image.open(path) as opened:
        image = opened.convert('RGB')
    draw = ImageDraw.Draw(image)
    for item in [item for item in detections if item['score'] >= 0.25][:40]:
        box = item['bbox_xyxy']
        draw.rectangle(box, outline='red', width=max(1, round(min(image.size) / 300)))
        draw.text((box[0], max(0, box[1]-12)), f"smoke {item['score']:.2f}", fill='red')
    image.save(output)


def decode_output(raw, torch):
    while isinstance(raw, (tuple, list)):
        if not raw:
            raise ValueError('Empty model output.')
        raw = raw[0]
    if not isinstance(raw, torch.Tensor) or raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[-1] != 6:
        raise ValueError(f'Model did not return decoded [1,N,6] predictions: {getattr(raw, "shape", type(raw))}')
    if raw.dtype != torch.float32:
        raise ValueError(f'Model returned {raw.dtype}; strict FP32 is required.')
    return raw


def native_yolov5_metrics(predictions, annotation, selected, torch):
    """Use exact vendored V5 metric and matching functions on the same predictions."""
    candidates = [ROOT/'vendor_original/yolov5', ROOT/'vendor/yolov5', ROOT/'vendor/yolov5-7.0.6/yolov5']
    vendor = next((p for p in candidates if (p/'utils/metrics.py').is_file() and (p/'val.py').is_file()), None)
    if vendor is None:
        raise FileNotFoundError('Native AP diagnostic requires vendored yolov5 utils/metrics.py and val.py.')
    metrics_source, validation_source = vendor/'utils/metrics.py', vendor/'val.py'
    namespace = {'np': np, 'torch': torch, 'Path': Path}
    # Extract the original function definitions without importing the package's
    # training helpers or torchvision. No function implementation is rewritten.
    for source, needed in [(metrics_source, {'smooth', 'compute_ap', 'ap_per_class', 'box_iou'}),
                           (validation_source, {'process_batch'})]:
        tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in needed]
        if {node.name for node in functions} != needed or any(node.decorator_list for node in functions):
            raise ValueError(f'Unexpected native metric source structure: {source}')
        selected_tree = ast.Module(body=functions, type_ignores=[])
        exec(compile(selected_tree, str(source), 'exec'), namespace)
    by_image, targets = {}, {}
    for item in predictions:
        by_image.setdefault(item['image_id'], []).append(item)
    for item in annotation['annotations']:
        if not item.get('iscrowd', 0) and not item.get('ignore', 0):
            targets.setdefault(item['image_id'], []).append(item)
    stats = []
    iouv = torch.linspace(0.5, 0.95, 10, device='cpu')
    for image in selected:
        found, truth = by_image.get(image['id'], []), targets.get(image['id'], [])
        detections = torch.zeros((len(found), 6), dtype=torch.float32, device='cpu')
        labels = torch.zeros((len(truth), 5), dtype=torch.float32, device='cpu')
        for i, item in enumerate(found):
            x, y, width, height = item['bbox']
            detections[i] = torch.tensor([x, y, x+width, y+height, item['score'], 0], dtype=torch.float32)
        for i, item in enumerate(truth):
            x, y, width, height = item['bbox']
            labels[i] = torch.tensor([0, x, y, x+width, y+height], dtype=torch.float32)
        correct = namespace['process_batch'](detections, labels, iouv)
        stats.append((correct.numpy(), detections[:, 4].numpy(), detections[:, 5].numpy(), labels[:, 0].numpy()))
    arrays = [np.concatenate(items, axis=0) for items in zip(*stats)]
    if arrays[3].size == 0:
        raise ValueError('Native AP diagnostic has no non-crowd targets.')
    _, _, precision, recall, f1, ap, classes = namespace['ap_per_class'](*arrays, plot=False, names={0: 'smoke'})
    return {'ap': float(ap.mean()), 'ap50': float(ap[:, 0].mean()),
            'precision_at_max_f1': float(precision.mean()), 'recall_at_max_f1': float(recall.mean()),
            'f1_at_max_f1': float(f1.mean()), 'class_indices': classes.tolist(),
            'all_class_ious_ap': ap.tolist(), 'iou_thresholds': iouv.tolist(),
            'tool': 'yolov5 7.0.6 exact ap_per_class/compute_ap with exact val.process_batch matching',
            'metric_source_sha256': file_hash(metrics_source),
            'matching_source_sha256': file_hash(validation_source),
            'images': len(selected), 'target_instances': int(arrays[3].size), 'predictions': int(arrays[1].size),
            'scope': 'diagnostic on the same saved 640-square predictions; not author native 672-rectangular inference',
            'integration': '101-point interpolation integrated by numpy.trapz, distinct from COCOeval averaging'}


def evaluate(args, output):
    import torch
    if args.device.startswith('musa'):
        import torch_musa  # Register the MUSA device alias before constructing it.
    from smoke_runtime import load_model
    device = torch.device(args.device)
    accelerator = None if device.type == 'cpu' else getattr(torch, device.type)
    if accelerator is not None and not accelerator.is_available():
        raise RuntimeError(f'Requested accelerator unavailable: {args.device}')
    synchronize = (lambda: None) if accelerator is None else (lambda: accelerator.synchronize(device))
    targets = []
    if device.type == 'musa':
        targets = [('mudnn.allow_tf32', torch.backends.mudnn, 'allow_tf32'),
                   ('musa.matmul.allow_tf32', torch.backends.musa.matmul, 'allow_tf32')]
    elif device.type == 'cuda':
        targets = [('cudnn.allow_tf32', torch.backends.cudnn, 'allow_tf32'),
                   ('cuda.matmul.allow_tf32', torch.backends.cuda.matmul, 'allow_tf32')]
    flags = {'before': {}, 'after': {}, 'policy': 'strict FP32; TF32 disabled for convolution and matrix multiplication'}
    for name, owner, attribute in targets:
        flags['before'][name] = bool(getattr(owner, attribute))
        setattr(owner, attribute, False)
        flags['after'][name] = bool(getattr(owner, attribute))
        if flags['after'][name]:
            raise RuntimeError(f'Failed to disable TF32: {name}')
    torch.set_float32_matmul_precision('highest')
    flags['float32_matmul_precision'] = torch.get_float32_matmul_precision()
    selected, categories, annotation = inputs(args)
    model = load_model(args.model, device)
    model.eval()
    names = {int(i): str(name) for i, name in (model.names.items() if isinstance(model.names, dict) else enumerate(model.names))}
    if names != {0: 'smoke'}:
        raise ValueError(f'Unexpected model classes: {names}')
    for tensor in list(model.parameters()) + list(model.buffers()):
        if tensor.is_floating_point() and tensor.dtype != torch.float32:
            raise ValueError(f'Model contains a floating tensor with dtype {tensor.dtype}.')
    conf = args.conf_thres if args.conf_thres is not None else (0.25 if args.source else 0.001)
    iou = args.iou_thres if args.iou_thres is not None else (0.45 if args.source else 0.6)
    maximum = args.max_detections if args.max_detections is not None else (1000 if args.source else 300)
    model_sha = file_hash(args.model)
    print(f'Model: {MODEL_ID}\nModel SHA256: {model_sha}\nDevice: {device}\nImages: {len(selected)}', flush=True)
    print(f'Strict FP32 settings: {flags}', flush=True)
    print(f'640 square letterbox; confidence={conf}, IoU={iou}, max_detections={maximum}', flush=True)
    manifest = {'model_sha256': model_sha,
                'annotations_sha256': file_hash(args.annotations) if categories else None,
                'images': [{'image_id': item['id'], 'file_name': item['file_name'],
                            'sha256': file_hash(item['path'])} for item in selected]}
    manifest_path = output/'input_manifest.json'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    first, _ = preprocess(selected[0]['path'])
    warmup = torch.from_numpy(first).to(device)
    timings, predictions, examples = [], [], []
    with torch.no_grad():
        for _ in range(WARMUP):
            decode_output(model(warmup), torch)
        synchronize()
        del warmup
        for index, image in enumerate(selected):
            array, transform = preprocess(image['path'])
            if not args.source and (int(image['width']), int(image['height'])) != (transform['width'], transform['height']):
                raise ValueError(f'Actual image dimensions differ from annotation: {image["file_name"]}')
            tensor = torch.from_numpy(array).to(device)
            synchronize()
            start = time.perf_counter()
            raw = model(tensor)
            synchronize()
            seconds = time.perf_counter()-start
            timings.append({'image_id': image['id'], 'file_name': image['file_name'], 'forward_seconds': seconds})
            raw = decode_output(raw, torch)
            detections = postprocess(raw.detach().cpu().numpy(), transform, conf, iou, maximum)
            if categories:
                for item in detections:
                    x1, y1, x2, y2 = item['bbox_xyxy']
                    predictions.append({'image_id': image['id'], 'category_id': categories[0]['id'],
                                        'bbox': [x1, y1, x2-x1, y2-y1], 'score': item['score']})
            if index < 3:
                examples.append({'image_id': image['id'], 'source': str(image['path']),
                                 'transform': transform, 'detections': detections})
                save_preview(image['path'], detections, output/f'example_{index:02d}.jpg')
            del raw, tensor
            if index == 0 or (index+1) % 100 == 0 or index+1 == len(selected):
                print(f'Processed {index+1}/{len(selected)} real images.', flush=True)
    count = len(timings)
    if count != len(selected) or len({item['image_id'] for item in timings}) != count:
        raise RuntimeError('Actual timed image count differs from the input image set.')
    total = math.fsum(item['forward_seconds'] for item in timings)
    if total <= 0 or not math.isfinite(total):
        raise RuntimeError('Invalid elapsed forward time.')
    prediction_path = output/'predictions_coco.json'
    prediction_path.write_text(json.dumps(predictions, separators=(',', ':'), allow_nan=False)+'\n', encoding='utf-8')
    coco_metrics, native_metrics = None, None
    if categories:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        ground_truth = COCO(str(args.annotations))
        ground_truth.dataset.setdefault('info', {})
        if predictions:
            detected = ground_truth.loadRes(str(prediction_path))
        else:
            detected = COCO()
            detected.dataset = {'images': annotation['images'], 'categories': categories, 'annotations': []}
            detected.createIndex()
        evaluator = COCOeval(ground_truth, detected, 'bbox')
        evaluator.params.imgIds = [item['id'] for item in selected]
        evaluator.params.catIds = [categories[0]['id']]
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        coco_metrics = {'ap': float(evaluator.stats[0]), 'ap50': float(evaluator.stats[1]),
                        'all_coco_stats': evaluator.stats.tolist(),
                        'tool': 'pycocotools COCOeval bbox', 'iou_thresholds': evaluator.params.iouThrs.tolist(),
                        'max_detections_for_ap': 100}
        native_metrics = native_yolov5_metrics(predictions, annotation, selected, torch)
        print(f"YOLOv5 native AP diagnostic (same predictions): AP={native_metrics['ap']:.6%}, "
              f"AP50={native_metrics['ap50']:.6%}", flush=True)
    mode = 'single_image' if args.source else ('smoke_subset' if args.limit is not None else 'full_validation')
    report = {
        'completed_at_utc': datetime.now(timezone.utc).isoformat(), 'mode': mode, 'model': MODEL_ID,
        'model_path': str(args.model.resolve()), 'model_sha256': model_sha,
        'script_sha256': file_hash(__file__), 'runtime_script_sha256': file_hash(ROOT/'smoke_runtime.py'),
        'input_manifest': {'path': str(manifest_path), 'sha256': file_hash(manifest_path), 'images': count},
        'math_settings': flags,
        'device': {'requested': args.device,
                   'name': platform.processor() if accelerator is None else accelerator.get_device_name(device)},
        'software': {'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__,
                     'opencv': cv2.__version__, 'pillow': metadata.version('pillow'),
                     'pycocotools': metadata.version('pycocotools') if categories else None,
                     'torch_musa': metadata.version('torch_musa') if device.type == 'musa' else None,
                     'cuda_runtime': torch.version.cuda},
        'parameters': {'command': shlex.join(sys.argv), 'input_shape': [1, 3, SIDE, SIDE],
                       'dtype': 'float32', 'color_order': 'RGB', 'scale': 'uint8 / 255',
                       'resize_mode': 'YOLOv5 square letterbox', 'letterbox_color': [114, 114, 114],
                       'letterbox_auto': False, 'letterbox_scaleup': True,
                       'resize_interpolation': 'cv2.INTER_LINEAR',
                       'confidence_threshold': conf, 'iou_threshold': iou,
                       'max_detections': maximum, 'max_nms_candidates': MAX_NMS,
                       'nms': 'stable NumPy CPU class-aware NMS; exactly one smoke class',
                       'preview_confidence_threshold': 0.25,
                       'images_dir': str(args.images_dir.resolve()),
                       'annotations': str(args.annotations.resolve()) if categories else None,
                       'annotations_sha256': manifest['annotations_sha256']},
        'timing': {'total_forward_seconds': total, 'actual_timed_images': count,
                   'average_forward_ms_per_image': total/count*1000, 'warmup_iterations': WARMUP,
                   'formula': 'total_forward_seconds / actual_timed_images * 1000',
                   'timer': 'time.perf_counter', 'synchronize_before_and_after_forward': accelerator is not None,
                   'scope': 'original YOLOv5 model forward including Detect decode; excludes image IO, preprocessing, device transfer, CPU NMS, COCO evaluation and saving'},
        'coco_metrics': coco_metrics, 'yolov5_native_metrics': native_metrics,
        'category_mapping': [{'class_index': 0, 'source_label': 'smoke',
                              'category_id': categories[0]['id'], 'category_name': categories[0]['name']}] if categories else [],
        'notes': ['Original YOLOv5 Detect already applies sigmoid and decodes xywh; neither is repeated.',
                  'Detection confidence is objectness multiplied by class probability exactly once.',
                  'COCO AP/AP50 use maxDets=100 even when model postprocessing retains up to 300 predictions.',
                  'YOLOv5 native metrics are a separate integration diagnostic on the same 640-square predictions; the author native rectangular validator can use a different input shape.',
                  'Subset/single-image runs are smoke checks and cannot be reported as full validation precision.'],
    }
    with (output/'forward_timings.csv').open('x', encoding='utf-8', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=['image_id', 'file_name', 'forward_seconds'])
        writer.writeheader()
        writer.writerows(timings)
    (output/'examples.json').write_text(json.dumps(examples, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    (output/'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    summary = f'模型：{MODEL_ID}\n运行模式：{mode}\n设备：{args.device}\n'
    if coco_metrics:
        summary += f"AP（IoU 0.50:0.95）：{coco_metrics['ap']:.6%}\nAP50：{coco_metrics['ap50']:.6%}\n"
        summary += (f"YOLOv5 原生积分诊断（同一批预测，非作者原验证流程）："
                    f"AP={native_metrics['ap']:.6%}，AP50={native_metrics['ap50']:.6%}\n")
    summary += (f'实际计时图片数：{count}\n模型前向总耗时：{total:.9f} 秒\n'
                f'平均前向耗时：{total:.9f} / {count} × 1000 = {total/count*1000:.6f} ms/图\n'
                '数学精度：FP32，卷积和矩阵乘法 TF32 均关闭。\n'
                '前向计时包含原模型 Detect 解码；预处理、传输、NMS 和 COCO 评测不计入。\n'
                f'结果目录：{output}\n')
    if mode != 'full_validation':
        summary += '注意：这是单图/子集运行，不能作为全量精度结果。\n'
    (output/'summary.txt').write_text(summary, encoding='utf-8')
    print('\n'+summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['musa:0', 'cuda:0', 'cpu'], default='musa:0')
    parser.add_argument('--model', type=Path, default=ROOT/'model/model.pt')
    parser.add_argument('--images-dir', type=Path, default=ROOT/'data/validation/images')
    parser.add_argument('--annotations', type=Path, default=ROOT/'data/validation/annotations.json')
    parser.add_argument('--source', type=Path, help='One real input image; no AP is calculated.')
    parser.add_argument('--limit', type=int, help='Run first N image IDs as an explicitly labeled smoke subset.')
    parser.add_argument('--conf-thres', type=float, help='Default .001 for COCO validation; .25 for --source.')
    parser.add_argument('--iou-thres', type=float, help='Default .6 for COCO validation; .45 for --source.')
    parser.add_argument('--max-detections', type=int, help='Default300 for validation; 1000 for --source.')
    parser.add_argument('--output', type=Path, help='A new result directory; existing directories are rejected.')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive.')
    if args.source and args.limit is not None:
        parser.error('--source and --limit are mutually exclusive.')
    if any(v is not None and not 0 <= v <= 1 for v in [args.conf_thres, args.iou_thres]):
        parser.error('NMS thresholds must be between zero and one.')
    if args.max_detections is not None and args.max_detections <= 0:
        parser.error('--max-detections must be positive.')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output = (args.output or ROOT/'results'/f'smoke_{args.device.replace(":", "_")}_{stamp}').resolve()
    output.mkdir(parents=True, exist_ok=False)
    stdout, stderr = sys.stdout, sys.stderr
    with (output/'run.log').open('x', encoding='utf-8') as log:
        sys.stdout, sys.stderr = Tee(stdout, log), Tee(stderr, log)
        try:
            print(f'Command: {shlex.join(sys.argv)}\nOutput: {output}', flush=True)
            evaluate(args, output)
        except KeyboardInterrupt:
            print('Evaluation interrupted.', file=sys.stderr)
            return 130
        except Exception:
            traceback.print_exc()
            return 1
        finally:
            sys.stdout, sys.stderr = stdout, stderr
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
