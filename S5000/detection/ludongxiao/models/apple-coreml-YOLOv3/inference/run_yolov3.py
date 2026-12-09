#!/usr/bin/env python3
"""Run Apple's published YOLOv3 graph on real images and evaluate COCO AP."""
from __future__ import annotations

import argparse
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
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
COCO_ROOT = Path('/home/ecs-user/workspace/wangxu/test_datasets/coco2017')
SIDE, WARMUP = 416, 20
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.log.write(text)
        self.log.flush()
        return self.stream.write(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def preprocess(path, mode, scale):
    with Image.open(path) as opened:
        image = opened.convert('RGB')
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f'Invalid image dimensions: {path}')
    if mode == 'letterbox':
        ratio = min(SIDE / width, SIDE / height)
        resized = (max(1, int(width * ratio)), max(1, int(height * ratio)))
        left, top = (SIDE - resized[0]) // 2, (SIDE - resized[1]) // 2
        prepared = Image.new('RGB', (SIDE, SIDE), (128, 128, 128))
        prepared.paste(image.resize(resized, Image.Resampling.BICUBIC), (left, top))
    else:
        resized, left, top = (SIDE, SIDE), 0, 0
        prepared = image.resize(resized, Image.Resampling.BICUBIC)
    array = np.asarray(prepared, dtype=np.float32) * np.float32(scale)
    array = np.ascontiguousarray(array.transpose(2, 0, 1)[None])
    transform = {'width': width, 'height': height, 'scale_x': resized[0] / width,
                 'scale_y': resized[1] / height, 'pad_left': left, 'pad_top': top}
    return array, transform


def nms(boxes, scores, threshold):
    order = np.argsort(-scores, kind='stable')
    keep = []
    areas = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    while order.size:
        index = int(order[0])
        keep.append(index)
        rest = order[1:]
        if not rest.size:
            break
        intersection_wh = np.maximum(0, np.minimum(boxes[index, 2:], boxes[rest, 2:])
                                     - np.maximum(boxes[index, :2], boxes[rest, :2]))
        intersection = intersection_wh[:, 0] * intersection_wh[:, 1]
        union = areas[index] + areas[rest] - intersection
        overlap = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        order = rest[overlap <= threshold]
    return keep


def postprocess(confidence, coordinates, transform, conf_threshold, iou_threshold, maximum):
    if confidence.shape != (10647, 80) or coordinates.shape != (10647, 4):
        raise ValueError(f'Unexpected raw output shapes: {confidence.shape}, {coordinates.shape}')
    if not np.isfinite(confidence).all() or not np.isfinite(coordinates).all():
        raise ValueError('Nonfinite model outputs; evaluation cannot silently discard them.')
    classes = confidence.argmax(axis=1)
    scores = confidence[np.arange(confidence.shape[0]), classes]
    selected = scores > conf_threshold
    scores, classes, centers = scores[selected], classes[selected], coordinates[selected] * SIDE
    boxes = np.concatenate((centers[:, :2] - centers[:, 2:] / 2,
                            centers[:, :2] + centers[:, 2:] / 2), axis=1)
    # Core ML PickTop.perClass assigns the highest-scoring class to each box,
    # then suppresses boxes independently within that assigned class.
    kept = []
    for class_id in np.unique(classes):
        indexes = np.flatnonzero(classes == class_id)
        kept.extend(indexes[nms(boxes[indexes], scores[indexes], iou_threshold)])
    kept = sorted(kept, key=lambda i: -float(scores[i]))[:maximum]
    detections = []
    for index in kept:
        box = boxes[index].astype(np.float64)
        box[[0, 2]] = (box[[0, 2]] - transform['pad_left']) / transform['scale_x']
        box[[1, 3]] = (box[[1, 3]] - transform['pad_top']) / transform['scale_y']
        box[[0, 2]] = np.clip(box[[0, 2]], 0, transform['width'])
        box[[1, 3]] = np.clip(box[[1, 3]], 0, transform['height'])
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        detections.append({'class_index': int(classes[index]), 'score': float(scores[index]),
                           'bbox_xyxy': box.tolist()})
    return detections


def inputs(args):
    if args.source:
        if not args.source.is_file():
            raise FileNotFoundError(args.source)
        return [{'id': 0, 'file_name': args.source.name, 'path': args.source.resolve()}], None, None
    annotation = json.loads(args.annotations.read_text(encoding='utf-8'))
    images = sorted(annotation['images'], key=lambda item: item['id'])
    categories = sorted(annotation['categories'], key=lambda item: item['id'])
    if len(categories) != 80 or len({item['id'] for item in categories}) != 80:
        raise ValueError('Expected the 80 COCO categories in ascending category-ID order.')
    if len({item['id'] for item in images}) != len(images):
        raise ValueError('Duplicate annotation image IDs.')
    if args.limit is None:
        files = [p for p in args.images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        if len(images) != 5000 or len(files) != 5000:
            raise ValueError(f'Full COCO validation requires 5000 annotated and actual images; got {len(images)}, {len(files)}.')
    else:
        if args.limit > len(images):
            raise ValueError('--limit is greater than the available annotation image count.')
        images = images[:args.limit]
    selected = []
    for image in images:
        path = args.images_dir / image['file_name']
        if not path.is_file():
            raise FileNotFoundError(f'Validation image is missing; images cannot be skipped: {path}')
        selected.append({**image, 'path': path.resolve()})
    if not selected:
        raise ValueError('No evaluation images selected.')
    return selected, categories, annotation


def save_preview(path, detections, names, output):
    with Image.open(path) as opened:
        image = opened.convert('RGB')
    draw = ImageDraw.Draw(image)
    for item in [item for item in detections if item['score'] >= 0.25][:40]:
        box = item['bbox_xyxy']
        draw.rectangle(box, outline='red', width=max(1, round(min(image.size) / 300)))
        draw.text((box[0], max(0, box[1] - 12)),
                  f"{names[item['class_index']]} {item['score']:.2f}", fill='red')
    image.save(output)


def evaluate(args, output):
    import torch
    if args.device.startswith('musa'):
        import torch_musa  # Registers the MUSA device alias before constructing it.
    from coreml_yolov3_torch import CoreMLYOLOv3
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
    math_flags = {'before': {}, 'after': {}, 'policy': 'strict FP32; TF32 disabled for convolution and matrix multiplication'}
    for name, owner, attribute in targets:
        math_flags['before'][name] = bool(getattr(owner, attribute))
        setattr(owner, attribute, False)
        math_flags['after'][name] = bool(getattr(owner, attribute))
        if math_flags['after'][name]:
            raise RuntimeError(f'Failed to disable TF32: {name}')
    math_flags['float32_matmul_precision'] = torch.get_float32_matmul_precision()
    selected, categories, annotation = inputs(args)
    model = CoreMLYOLOv3(args.model).to(device).eval()
    mapping = [{'class_index': index, 'source_label': model.class_names[index],
                'category_id': item['id'], 'category_name': item['name']}
               for index, item in enumerate(categories)] if categories else []
    conf = args.conf_thres if args.conf_thres is not None else (0.5 if args.source else 0.001)
    iou = args.iou_thres if args.iou_thres is not None else (0.1 if args.source else 0.6)
    print(f'Model SHA256: {model.model_sha256}\nDevice: {device}\nImages: {len(selected)}', flush=True)
    print(f'Strict FP32 math settings: {math_flags}', flush=True)
    print(f'Resize: {args.resize_mode}; NMS confidence={conf}, IoU={iou}, max_detections={args.max_detections}', flush=True)
    manifest = {'model_sha256': model.model_sha256,
                'annotations_sha256': file_hash(args.annotations) if categories else None,
                'images': [{'image_id': image['id'], 'file_name': image['file_name'],
                            'sha256': file_hash(image['path'])} for image in selected]}
    manifest_path = output/'input_manifest.json'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    first, _ = preprocess(selected[0]['path'], args.resize_mode, model.input_scale)
    warmup = torch.from_numpy(first).to(device)
    timings, predictions, examples = [], [], []
    with torch.no_grad():
        for _ in range(WARMUP):
            model(warmup)
        synchronize()
        del warmup
        for index, image in enumerate(selected):
            array, transform = preprocess(image['path'], args.resize_mode, model.input_scale)
            tensor = torch.from_numpy(array).to(device)
            synchronize()
            start = time.perf_counter()
            raw = model(tensor)
            synchronize()
            seconds = time.perf_counter() - start
            timings.append({'image_id': image['id'], 'file_name': image['file_name'], 'forward_seconds': seconds})
            detection = postprocess(raw['raw_confidence'].detach().cpu().numpy(),
                                    raw['raw_coordinates'].detach().cpu().numpy(), transform,
                                    conf, iou, args.max_detections)
            if categories:
                for item in detection:
                    x1, y1, x2, y2 = item['bbox_xyxy']
                    predictions.append({'image_id': image['id'], 'category_id': mapping[item['class_index']]['category_id'],
                                        'bbox': [x1, y1, x2 - x1, y2 - y1], 'score': item['score']})
            if index < 3:
                example = {'image_id': image['id'], 'source': str(image['path']), 'detections': detection}
                examples.append(example)
                save_preview(image['path'], detection, model.class_names, output/f'example_{index:02d}.jpg')
            del raw, tensor
            if index == 0 or (index + 1) % 100 == 0 or index + 1 == len(selected):
                print(f'Processed {index + 1}/{len(selected)} real images.', flush=True)
    count = len(timings)
    total = math.fsum(item['forward_seconds'] for item in timings)
    if count != len(selected) or total <= 0 or not math.isfinite(total):
        raise RuntimeError('Actual timing count or elapsed time is invalid.')
    prediction_path = output/'predictions_coco.json'
    prediction_path.write_text(json.dumps(predictions, separators=(',', ':'), allow_nan=False) + '\n', encoding='utf-8')
    coco_metrics = None
    if categories:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        ground_truth = COCO(str(args.annotations))
        if predictions:
            detected = ground_truth.loadRes(str(prediction_path))
        else:
            detected = COCO()
            detected.dataset = {'images': annotation['images'], 'categories': categories, 'annotations': []}
            detected.createIndex()
        evaluator = COCOeval(ground_truth, detected, 'bbox')
        evaluator.params.imgIds = [item['id'] for item in selected]
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        coco_metrics = {'ap': float(evaluator.stats[0]), 'ap50': float(evaluator.stats[1]),
                        'all_coco_stats': evaluator.stats.tolist()}
    mode = 'single_image' if args.source else ('smoke_subset' if args.limit is not None else 'full_coco_val2017')
    report = {
        'completed_at_utc': datetime.now(timezone.utc).isoformat(), 'mode': mode,
        'model': 'apple/coreml-YOLOv3', 'model_path': str(args.model.resolve()), 'model_sha256': model.model_sha256,
        'script_sha256': file_hash(__file__), 'runtime_script_sha256': file_hash(ROOT/'coreml_yolov3_torch.py'),
        'input_manifest': {'path': str(manifest_path), 'sha256': file_hash(manifest_path), 'images': len(selected)},
        'math_settings': math_flags,
        'device': {'requested': args.device, 'name': platform.processor() if accelerator is None else accelerator.get_device_name(device)},
        'software': {'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__,
                     'coremltools': metadata.version('coremltools'), 'pillow': metadata.version('pillow'),
                     'pycocotools': metadata.version('pycocotools') if categories else None,
                     'torch_musa': metadata.version('torch_musa') if device.type == 'musa' else None,
                     'cuda_runtime': torch.version.cuda},
        'parameters': {'command': shlex.join(sys.argv), 'input_shape': [1, 3, SIDE, SIDE], 'dtype': 'float32',
                       'input_scale_from_model': model.input_scale, 'resize_mode': args.resize_mode,
                       'confidence_threshold': conf, 'iou_threshold': iou, 'max_detections': args.max_detections,
                       'original_pipeline_nms': model.original_nms,
                       'preview_confidence_threshold': 0.25,
                       'images_dir': str(args.images_dir), 'annotations': str(args.annotations) if categories else None,
                       'annotations_sha256': file_hash(args.annotations) if categories else None},
        'timing': {'total_forward_seconds': total, 'actual_timed_images': count,
                   'average_forward_ms_per_image': total / count * 1000, 'warmup_iterations': WARMUP,
                   'formula': 'total_forward_seconds / actual_timed_images * 1000',
                   'timer': 'time.perf_counter', 'synchronize_before_and_after_forward': accelerator is not None,
                   'scope': 'published neural network including its decode graph; excludes image IO, preprocessing, device transfer, CPU NMS, COCO evaluation and saving'},
        'coco_metrics': coco_metrics, 'category_mapping': mapping,
        'notes': ['PyTorch execution of the published Core ML neural-network graph; native Core ML runtime is not used.',
                  'Class scores and decoded coordinates are graph outputs; no second sigmoid or objectness multiplication is applied.',
                  'Core ML PickTop.perClass: each box is assigned its argmax class before per-class NMS.',
                  'Subset/single-image results are smoke checks and must not be reported as full-dataset AP.'],
    }
    with (output/'forward_timings.csv').open('x', encoding='utf-8', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=['image_id', 'file_name', 'forward_seconds'])
        writer.writeheader()
        writer.writerows(timings)
    (output/'examples.json').write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding='utf-8')
    (output/'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    summary = f'模型：apple/coreml-YOLOv3\n运行模式：{mode}\n设备：{args.device}\n'
    if coco_metrics:
        summary += f"AP：{coco_metrics['ap']:.6%}\nAP50：{coco_metrics['ap50']:.6%}\n"
    summary += (f'实际计时图片数：{count}\n模型前向总耗时：{total:.9f} 秒\n'
                f'平均前向耗时：{total:.9f} / {count} × 1000 = {total / count * 1000:.6f} ms/图\n'
                '数学精度：FP32，卷积和矩阵乘法 TF32 均关闭。\n预览只绘制分数不低于 0.25 的框，不影响完整评测预测。\n'
                f'结果目录：{output}\n')
    if mode != 'full_coco_val2017':
        summary += '注意：这是单图/子集运行，不是全量精度结果。\n'
    (output/'summary.txt').write_text(summary, encoding='utf-8')
    print('\n' + summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['musa:0', 'cuda:0', 'cpu'], default='musa:0')
    parser.add_argument('--model', type=Path, default=ROOT/'model/YOLOv3.mlmodel')
    parser.add_argument('--images-dir', type=Path, default=COCO_ROOT/'val2017')
    parser.add_argument('--annotations', type=Path, default=COCO_ROOT/'annotations/instances_val2017.json')
    parser.add_argument('--source', type=Path, help='Run one image without annotations instead of COCO evaluation.')
    parser.add_argument('--limit', type=int, help='Smoke-test the first N image IDs; never labeled full AP.')
    parser.add_argument('--resize-mode', choices=['letterbox', 'stretch'], default='letterbox')
    parser.add_argument('--conf-thres', type=float, help='Default: 0.001 for COCO, original 0.5 for a single image.')
    parser.add_argument('--iou-thres', type=float, help='Default: 0.6 for COCO, original 0.1 for a single image.')
    parser.add_argument('--max-detections', type=int, default=100)
    parser.add_argument('--output', type=Path, help='A new output directory; existing directories are rejected.')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive.')
    if args.source and args.limit is not None:
        parser.error('--source and --limit are mutually exclusive.')
    if any(value is not None and not 0 <= value <= 1 for value in (args.conf_thres, args.iou_thres)):
        parser.error('NMS thresholds must be between zero and one.')
    if args.max_detections <= 0:
        parser.error('--max-detections must be positive.')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output = (args.output or ROOT/'results'/f'yolov3_{args.device.replace(":", "_")}_{stamp}').resolve()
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
