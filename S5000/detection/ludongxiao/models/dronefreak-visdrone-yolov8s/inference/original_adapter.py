"""Reuse the verified eleven-class network and evaluate the source's annotated classes."""
import numpy as np
import torch

import adapter
from coco_output import read_json, write_json


def load(root, device, categories, stage):
    classes = {row['id']: row['name'] for row in categories}
    expected = {key + 1: name for key, name in adapter.NAMES.items()}
    if not classes or any(expected.get(key) != name for key, name in classes.items()):
        raise ValueError('Source categories must use original model ID + 1 and original names')
    model, _, prepare, _ = adapter.load(
        root, device, [dict(id=k, name=v) for k, v in adapter.COCO_CLASSES.items()], stage)
    info = read_json(stage / 'model_info.json')
    info.update(
        evaluation_scope='VisDrone2019-DET full original val; all eleven source labels, no COCO vehicle filtering',
        nms_scope='All original eleven classes before selecting this source annotation scope',
        category_mapping=[dict(model_id=k - 1, model_name=v, category_id=k)
                          for k, v in sorted(classes.items())],
        excluded_model_labels={str(k): v for k, v in adapter.NAMES.items() if k + 1 not in classes},
    )
    write_json(stage / 'model_info.json', info)
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import scale_boxes

    def decode(raw, shape, image):
        if shape != (image['height'], image['width']):
            raise ValueError('Source image dimensions differ from prepared annotations')
        prediction = raw[0].detach().cpu().clone()
        if prediction.shape != (1, 15, 33600) or not torch.isfinite(prediction).all():
            raise ValueError('Unexpected original model output')
        rows = non_max_suppression(prediction, conf_thres=.001, iou_thres=.7,
                                   max_det=500, multi_label=True, agnostic=False)[0]
        height, width = shape
        gain = adapter.SIDE / max(shape)
        padding = ((adapter.SIDE - round(width * gain)) // 2,
                   (adapter.SIDE - round(height * gain)) // 2)
        scale_boxes((adapter.SIDE, adapter.SIDE), rows[:, :4], shape,
                    ratio_pad=((gain, gain), padding))
        result = rows.numpy()
        if len(result) > 500 or not np.isfinite(result).all():
            raise ValueError('Invalid original eleven-class NMS output')
        return [(int(row[5]) + 1, row[:4], row[4]) for row in result
                if int(row[5]) + 1 in classes]

    return model, classes, prepare, decode
