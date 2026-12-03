"""Original CourtSide YOLO11n checkpoint, with an explicit two-class COCO scope."""
from importlib import import_module
import os

import torch

from coco_output import read_json, sha256, write_json

VERSION = '8.3.228'
SIDE = 640
REVISION = '2c66f41b89ec4614f652f52c1c9593d0c00a5fad'
WEIGHT_SHA256 = 'be98152dc5ddcf5552d2b71ae6480d2c6bcf360a1f2369e21b4dc66da442dfcb'
NAMES = dict(enumerate([
    'racket', 'tennis_ball', 'bottom-dead-zone', 'court', 'left-doubles-alley',
    'left-service-box', 'net', 'right-doubles-alley', 'right-service-box', 'top-dead-zone',
]))
LABEL_TO_COCO = {0: 43, 1: 37}
COCO_CLASSES = {37: 'sports ball', 43: 'tennis racket'}
ALLOWED_GLOBALS = {
    'torch.nn.modules.activation.SiLU',
    'torch.nn.modules.batchnorm.BatchNorm2d',
    'torch.nn.modules.container.ModuleList',
    'torch.nn.modules.container.Sequential',
    'torch.nn.modules.conv.Conv2d',
    'torch.nn.modules.linear.Identity',
    'torch.nn.modules.pooling.MaxPool2d',
    'torch.nn.modules.upsampling.Upsample',
    'ultralytics.nn.modules.block.Attention',
    'ultralytics.nn.modules.block.Bottleneck',
    'ultralytics.nn.modules.block.C2PSA',
    'ultralytics.nn.modules.block.C3k',
    'ultralytics.nn.modules.block.C3k2',
    'ultralytics.nn.modules.block.DFL',
    'ultralytics.nn.modules.block.PSABlock',
    'ultralytics.nn.modules.block.SPPF',
    'ultralytics.nn.modules.conv.Concat',
    'ultralytics.nn.modules.conv.Conv',
    'ultralytics.nn.modules.conv.DWConv',
    'ultralytics.nn.modules.head.Detect',
    'ultralytics.nn.tasks.DetectionModel',
}


def load(root, device, categories, stage):
    official = {row['id']: row['name'] for row in categories}
    if any(official.get(key) != name for key, name in COCO_CLASSES.items()):
        raise ValueError('Official COCO sports ball37 / tennis racket43 mapping differs')
    cache = root / 'result/.cache/ultralytics'
    cache.mkdir(parents=True, exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(cache)
    os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
    os.environ.setdefault('YOLO_OFFLINE', 'true')
    import cv2
    import numpy as np
    import torchvision
    import ultralytics
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import SETTINGS
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import scale_boxes
    SETTINGS.update({'sync': False})
    if ultralytics.__version__ != VERSION or not torchvision.extension._has_ops():
        raise RuntimeError('Expected Ultralytics8.3.228 and native TorchVision CPU NMS')
    weights = root / 'weights'
    source = read_json(weights / 'source_manifest.json')
    if (source['repository'] != 'Davidsv/CourtSide-Computer-Vision-v1'
            or source['revision'] != REVISION or source['sha256'].get('model.pt') != WEIGHT_SHA256):
        raise ValueError('Unexpected original CourtSide checkpoint identity')
    for name, expected in source['sha256'].items():
        if sha256(weights / name) != expected:
            raise ValueError(f'Published file SHA256 mismatch: {name}')
    checkpoint_path = weights / 'model.pt'
    if checkpoint_path.stat().st_size != 5488986:
        raise ValueError('Unexpected original model.pt byte count')
    inspected = read_json(root / 'sources/checkpoint_inspection.json')
    if set(inspected['safe_globals']) != ALLOWED_GLOBALS:
        raise ValueError('Inspected safe globals differ from the explicit 21-type allowlist')
    needed = set(torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint_path))
    if needed != ALLOWED_GLOBALS:
        raise ValueError(f'Unexpected checkpoint types: {sorted(needed.symmetric_difference(ALLOWED_GLOBALS))}')
    allowed = []
    for name in sorted(needed):
        module, attribute = name.rsplit('.', 1)
        allowed.append(getattr(import_module(module), attribute))
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model = (checkpoint.get('ema') or checkpoint['model']).float()
    head, args = model.model[-1], checkpoint['train_args']
    if (checkpoint['version'] != VERSION or args['imgsz'] != SIDE or args['iou'] != 0.7
            or args['max_det'] != 300 or model.names != NAMES or head.nc != 10
            or getattr(head, 'end2end', False) or head.reg_max != 16
            or model.stride.tolist() != [8.0, 16.0, 32.0]):
        raise ValueError('Original CourtSide version, labels or inference configuration differs')
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if parameters != 2591790:
        raise ValueError('Original CourtSide unfused parameter count differs')
    model = model.eval().fuse().to(device)
    letterbox = LetterBox(new_shape=(SIDE, SIDE), auto=False, scaleup=True, stride=32)
    write_json(stage / 'model_info.json', dict(
        weight_revision=REVISION, weight_sha256=WEIGHT_SHA256,
        weight_source_path='model.pt', variant='Original ten-class YOLO11n CourtSide checkpoint',
        training_ultralytics_version=checkpoint['version'], inference_ultralytics_version=VERSION,
        device=str(next(model.parameters()).device), dtype='float32', input_size=[SIDE, SIDE],
        original_names=NAMES, original_class_count=10, original_parameters_before_fusion=parameters,
        checkpoint_safe_globals=sorted(needed), checkpoint_loading='weights_only=True with an explicit scanned 21-type allowlist',
        nms_confidence=0.001, nms_iou=0.7, nms_max_detections=300,
        nms_multi_label=True, nms_agnostic=False, nms_device='cpu',
        nms_scope='All original10 classes before two-class COCO filtering',
        nms_before_category_mapping=True, extra_nms_after_category_mapping=False,
        confidence_policy='Task AP lower bound0.001; checkpoint validation IoU0.7/max_det300; model-card predict0.25/0.45 is not the AP setting',
        category_mapping=[dict(model_id=key, model_name=NAMES[key], category_id=value,
                               coco_name=COCO_CLASSES[value]) for key, value in LABEL_TO_COCO.items()],
        excluded_model_labels={str(key): name for key, name in NAMES.items() if key not in LABEL_TO_COCO},
        evaluation_scope='Explicit COCO two-class cross-domain scope: sports ball37 and tennis racket43; all5000 images including negatives; not native10-class or COCO80 AP',
        fusion='Original Ultralytics CPU FP32 Conv+BN inference fusion before device transfer',
        preprocessing='Native640x640 centered114 LetterBox(auto=False,scaleup=True,stride32), BGR to RGB, CHW FP32 /255',
        math_settings=dict(dtype='float32', batch_size=1,
                           float32_matmul_precision=torch.get_float32_matmul_precision()),
    ))

    def prepare(path):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError(f'Cannot read image: {path}')
        padded = letterbox(image=image)
        chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
        return torch.from_numpy(chw).unsqueeze(0).float().div_(255), image.shape[:2]

    def decode(raw, shape, image):
        if shape != (image['height'], image['width']):
            raise ValueError(f"Image dimensions changed: {image['file_name']}")
        prediction = raw[0].detach().cpu().clone()
        if prediction.shape != (1, 14, 8400) or not torch.isfinite(prediction).all():
            raise ValueError('Unexpected original CourtSide output')
        rows = non_max_suppression(prediction, conf_thres=0.001, iou_thres=0.7,
                                   max_det=300, multi_label=True, agnostic=False)[0]
        height, width = shape
        gain = SIDE / max(shape)
        padding = ((SIDE-round(width*gain))//2, (SIDE-round(height*gain))//2)
        scale_boxes((SIDE, SIDE), rows[:, :4], shape, ratio_pad=((gain, gain), padding))
        if len(rows) > 300 or not torch.isfinite(rows).all():
            raise ValueError('Unexpected original ten-class NMS output')
        return ((LABEL_TO_COCO[int(row[5])], row[:4], row[4]) for row in rows.numpy()
                if int(row[5]) in LABEL_TO_COCO)

    return model, COCO_CLASSES, prepare, decode
