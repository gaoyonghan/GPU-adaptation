"""Original four-class football checkpoint, explicitly projected to two COCO classes."""
from importlib import import_module
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from coco_output import read_json, sha256, write_json

VERSION = '8.0.25'
CHECKPOINT_VERSION = '8.0.20'
SIDE = 800
CATEGORIES = {0: 'ball', 1: 'goalkeeper', 2: 'player', 3: 'referee'}
COCO_MAP = {0: 37, 1: 1, 2: 1, 3: 1}
COCO_CATEGORIES = {1: 'person', 37: 'sports ball'}
CONFIDENCE = 0.001
NMS_IOU = 0.7
MAX_DETECTIONS = 300
REVISION = '01c4d0e18813ac75a2c73cc35145bc240af85342'
WEIGHT_SHA256 = '844e9ad1ebafbd0c07f066e45aa87d9b87595dd9092dfee9cac3b10a6a5fa730'
ALLOWED_GLOBALS = {
    'torch.nn.modules.activation.SiLU',
    'torch.nn.modules.batchnorm.BatchNorm2d',
    'torch.nn.modules.container.ModuleList',
    'torch.nn.modules.container.Sequential',
    'torch.nn.modules.conv.Conv2d',
    'torch.nn.modules.pooling.MaxPool2d',
    'torch.nn.modules.upsampling.Upsample',
    'ultralytics.nn.modules.Bottleneck',
    'ultralytics.nn.modules.C2f',
    'ultralytics.nn.modules.Concat',
    'ultralytics.nn.modules.Conv',
    'ultralytics.nn.modules.DFL',
    'ultralytics.nn.modules.Detect',
    'ultralytics.nn.modules.SPPF',
    'ultralytics.nn.tasks.DetectionModel',
    'ultralytics.yolo.utils.IterableSimpleNamespace',
}


def load(root, device, categories, stage):
    official = {row['id']: row['name'] for row in categories}
    if any(official.get(key) != name for key, name in COCO_CATEGORIES.items()):
        raise ValueError('Official COCO person1/sports ball37 categories are missing or renamed')
    private_home = root / 'result/.cache/runtime_home'
    config_dir = private_home / '.config/Ultralytics'
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(config_dir)
    settings = config_dir / 'settings.yaml'
    if not settings.exists():
        settings_data = dict(
            datasets_dir=str(root.parents[3] / 'dataset'), weights_dir=str(root / 'weights'),
            runs_dir=str(root / 'result'), sync=False, uuid=0, settings_version='0.0.1',
        )
        with TemporaryDirectory(dir=config_dir) as temporary:
            staged = Path(temporary) / settings.name
            write_json(staged, settings_data)
            staged.replace(settings)

    import cv2
    import numpy as np
    import torchvision
    # Version 8.0.25 ignores YOLO_CONFIG_DIR and calls Path.home() on import.
    # Isolate that configuration lookup without changing HOME or model code.
    with patch.object(Path, 'home', return_value=private_home):
        import ultralytics
        from ultralytics.yolo.data.augment import LetterBox
        from ultralytics.yolo.utils.ops import non_max_suppression, scale_boxes

    if ultralytics.__version__ != VERSION or not torchvision.extension._has_ops():
        raise RuntimeError(f'Expected Ultralytics {VERSION} and native TorchVision CPU NMS')
    weights = root / 'weights'
    source = read_json(weights / 'source_manifest.json')
    if (source['repository'] != 'uisikdag/yolo-v8-football-players-detection'
            or source['revision'] != REVISION or source['sha256'].get('best.pt') != WEIGHT_SHA256):
        raise ValueError('Unexpected publisher repository, revision or original weight hash')
    for filename, expected in source['sha256'].items():
        if sha256(weights / filename) != expected:
            raise ValueError(f'Published model file SHA256 mismatch: {filename}')
    exported = read_json(weights / 'config.json')
    if exported['input_size'] != SIDE or exported['ultralytics_version'] != VERSION:
        raise ValueError('Unexpected publisher input size or Ultralytics version')
    checkpoint_path = weights / 'best.pt'
    if checkpoint_path.stat().st_size != 22494328 or sha256(checkpoint_path) != WEIGHT_SHA256:
        raise ValueError('Original football checkpoint size/hash mismatch')
    needed = set(torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint_path))
    unknown = needed - ALLOWED_GLOBALS
    if unknown:
        raise ValueError(f'Unexpected checkpoint types: {sorted(unknown)}')
    allowed = []
    for name in sorted(needed):
        module, attribute = name.rsplit('.', 1)
        allowed.append(getattr(import_module(module), attribute))
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model = (checkpoint.get('ema') or checkpoint['model']).float()
    if (checkpoint['version'] != CHECKPOINT_VERSION or checkpoint['train_args']['imgsz'] != SIDE
            or model.names != CATEGORIES or model.model[-1].nc != 4):
        raise ValueError(f"Checkpoint metadata differs: version={checkpoint.get('version')}, "
                         f"training_imgsz={checkpoint.get('train_args', {}).get('imgsz')}, "
                         f"names={model.names}, nc={model.model[-1].nc}")
    original_parameters = sum(parameter.numel() for parameter in model.parameters())
    model = model.eval().fuse().to(device)
    preprocess = LetterBox(new_shape=(SIDE, SIDE), auto=False, scaleup=True, stride=32)
    write_json(stage / 'model_info.json', dict(
        variant='Original four-class YOLOv8s football checkpoint', weight_source_path='best.pt',
        weight_revision=REVISION, weight_sha256=WEIGHT_SHA256,
        training_ultralytics_version=checkpoint['version'], inference_ultralytics_version=ultralytics.__version__,
        device=str(next(model.parameters()).device), dtype='float32', input_size=[SIDE, SIDE],
        original_names=CATEGORIES, original_class_count=4,
        original_parameters_before_fusion=original_parameters,
        checkpoint_safe_globals=sorted(needed), checkpoint_loading='weights_only=True with an explicit scanned allowlist',
        nms_confidence=CONFIDENCE, nms_iou=NMS_IOU, nms_max_detections=MAX_DETECTIONS,
        nms_multi_label=True, nms_agnostic=False, nms_device='cpu', nms_before_category_mapping=True,
        extra_nms_after_category_mapping=False,
        category_mapping=[dict(model_id=key, model_name=name, category_id=COCO_MAP[key],
                               category_name=COCO_CATEGORIES[COCO_MAP[key]]) for key, name in CATEGORIES.items()],
        evaluation_scope='Explicit cross-domain projection to person/sports ball; all5000 images including negatives; not native4-class or COCO80 AP',
        fusion='Original Ultralytics CPU FP32 Conv+BN inference fusion before device transfer',
        math_settings=dict(dtype='float32', batch_size=1, float32_matmul_precision=torch.get_float32_matmul_precision()),
    ))

    def prepare(path):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError(f'Cannot read image: {path}')
        padded = preprocess(image=image)
        chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
        return torch.from_numpy(chw).unsqueeze(0).float().div_(255), image.shape[:2]

    def decode(raw, shape, image):
        if shape != (image['height'], image['width']):
            raise ValueError(f"Unexpected dimensions: {image['file_name']}")
        prediction = raw[0].detach().cpu()
        if prediction.shape != (1, 8, 13125) or not torch.isfinite(prediction).all():
            raise ValueError(f"Unexpected original football output: {image['file_name']}")
        rows = non_max_suppression(
            prediction, conf_thres=CONFIDENCE, iou_thres=NMS_IOU,
            max_det=MAX_DETECTIONS, multi_label=True, agnostic=False,
        )[0]
        height, width = shape
        gain = SIDE / max(shape)
        padding = ((SIDE - round(width * gain)) // 2, (SIDE - round(height * gain)) // 2)
        scale_boxes((SIDE, SIDE), rows[:, :4], shape, ratio_pad=((gain, gain), padding))
        if (len(rows) > MAX_DETECTIONS or not torch.isfinite(rows).all()
                or any(float(value) != int(value) or int(value) not in CATEGORIES for value in rows[:, 5])):
            raise ValueError('Unexpected native four-class NMS result')
        return ((COCO_MAP[int(row[5])], row[:4], row[4]) for row in rows.numpy())

    return model, COCO_CATEGORIES, prepare, decode
