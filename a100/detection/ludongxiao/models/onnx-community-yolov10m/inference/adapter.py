"""Published FP32 YOLOv10m ONNX, original COCO80 names and processor settings."""
from decimal import Decimal, ROUND_HALF_UP
import math

import numpy as np
from PIL import Image
import torch

from coco_output import read_json, sha256, write_json


def load(root, device, categories, stage):
    import onnx
    import onnxruntime
    from graph_runtime import YOLOv10ONNX
    weights = root / 'weights'
    source = read_json(weights / 'source_manifest.json')
    for name, expected in source['sha256'].items():
        if sha256(weights / name) != expected:
            raise ValueError(f'Published file SHA256 mismatch: {name}')
    config, processor = read_json(weights / 'config.json'), read_json(weights / 'preprocessor_config.json')
    if processor != dict(do_normalize=False, do_pad=True, do_rescale=True, do_resize=True,
                         feature_extractor_type='ImageFeatureExtractor', pad_size=640,
                         resample=2, rescale_factor=1/255, size={'longest_edge': 640}):
        raise ValueError('Unexpected published processor configuration')
    ordered = sorted(categories, key=lambda row: row['id'])
    if len(ordered) != 80 or [config['id2label'][str(i)] for i in range(80)] != [row['name'] for row in ordered]:
        raise ValueError('Published labels do not match the complete ordered COCO80 dictionary')
    category_ids = [row['id'] for row in ordered]
    classes = {row['id']: row['name'] for row in ordered}
    model = YOLOv10ONNX(weights / 'model.onnx', topk_policy='stable_argsort').eval().to(device)
    write_json(stage / 'model_info.json', dict(
        weight_revision=source['revision'], weight_sha256=source['sha256']['model.onnx'],
        published_weight_file='onnx/model.onnx', variant='original unquantized FP32',
        execution_backend='Original ONNX nodes/initializers implemented with PyTorch tensors on selected device; not ONNX Runtime MUSA EP',
        onnx_version=onnx.__version__, onnxruntime_cpu_reference_version=onnxruntime.__version__,
        device=str(next(model.buffers()).device), dtype='float32', graph_summary=model.graph_summary,
        processor=dict(processor, backend='Pillow RGB bilinear resize / NumPy CPU; Transformers.js 2.17.2 processor sizing/padding rules'),
        image_size=[640, 640], padding='right and bottom zeros; original top-left origin',
        output_shape=[1, 300, 6], output_columns=['xmin','ymin','xmax','ymax','score','label_index'],
        confidence_threshold=0.0, postprocess='Original graph two-stage TopK300; no NMS, sigmoid or score renormalization added; CPU scale xyxy to original image',
        category_mapping=[dict(label_index=i, checkpoint_name=row['name'], category_id=row['id'], coco_name=row['name'])
                          for i, row in enumerate(ordered)],
    ))

    def prepare(path):
        with Image.open(path) as image:
            width, height = image.size
            scale = 640 / max(width, height)
            # JS Math.floor(Number(value.toFixed(2))) using the exact FP64 value.
            def dimension(value):
                return math.floor(Decimal.from_float(value).quantize(Decimal('.01'), rounding=ROUND_HALF_UP))
            resized_width, resized_height = dimension(width * scale), dimension(height * scale)
            image = image.convert('RGB').resize((resized_width, resized_height), Image.Resampling.BILINEAR)
            array = (np.asarray(image, dtype=np.float64) * (1 / 255)).astype(np.float32)
        padded = np.zeros((640, 640, 3), dtype=np.float32)
        padded[:resized_height, :resized_width] = array
        tensor = torch.from_numpy(np.ascontiguousarray(padded.transpose(2, 0, 1)[None]))
        return tensor, (height, width, resized_height, resized_width)

    def decode(raw, transform, image):
        height, width, resized_height, resized_width = transform
        if (height, width) != (image['height'], image['width']):
            raise ValueError('Original image size differs from official COCO metadata')
        output = raw.detach().cpu()
        if output.shape != (1, 300, 6) or not torch.isfinite(output).all():
            raise ValueError('Unexpected original end-to-end ONNX output')
        for xmin, ymin, xmax, ymax, score, label in output[0].tolist():
            index = int(label)
            if index != label or not 0 <= index < 80 or not 0 <= score <= 1:
                raise ValueError('Invalid score or original model label')
            if score > 0:
                yield category_ids[index], [xmin * width / resized_width, ymin * height / resized_height,
                                           xmax * width / resized_width, ymax * height / resized_height], score

    return model, classes, prepare, decode
