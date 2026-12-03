import hashlib
import json
import torch

import watermark_runtime as runtime


def load(root, device, categories, stage):
    path = root / "weights/best.pt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != "6ac71b6ab8db27ec7928b5176e60a359c65e1579a5c1d58cf2f98df30cf3085e":
        raise ValueError("Original Corzent weight identity differs")
    model, info = runtime.load_model(path, device)
    from coco_output import write_json
    write_json(stage / "model_info.json", dict(
        model="corzent/yolo11x_watermark_detection", device=str(device), dtype="float32",
        weight_sha256=digest, input_size=[1280,1280], confidence_threshold=0.001,
        nms_iou=0.7, max_detections=100, class_mapping={"0":"watermark -> category1"},
        precision=dict(batch_size=1,tf32=False), postprocessing="Unchanged original watermark_runtime.predictions"))
    classes = {1: "watermark"}

    def prepare(path):
        array, shape = runtime.preprocess(path)
        return torch.from_numpy(array), shape

    def decode(raw, shape, image):
        if tuple(shape) != (image["height"], image["width"]):
            raise ValueError(f'Unexpected image dimensions: {image["file_name"]}')
        rows = runtime.predictions(raw, shape, .001, .7, 100)
        return ((int(row[5]) + 1, row[:4], row[4]) for row in rows)

    return model, classes, prepare, decode
