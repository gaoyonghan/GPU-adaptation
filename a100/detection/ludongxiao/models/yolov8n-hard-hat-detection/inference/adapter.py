import os

import cv2
import numpy as np
import torch


def load(root, device, categories, stage):
    from hashlib import sha256
    from importlib.metadata import version

    weights = root / "weights/best.pt"
    expected = (root / "weights/best.pt.sha256").read_text().split()[0]
    if sha256(weights.read_bytes()).hexdigest() != expected:
        raise ValueError("The checkpoint differs from the verified local hard-hat weights.")
    if version("ultralytics") != "8.4.178":
        raise RuntimeError("Install the recorded Ultralytics 8.4.178 environment.")
    config = root / "result/.ultralytics"
    config.mkdir(exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config)
    from yolov8_s5000_infer import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import scale_boxes

    model = YOLO(str(weights)).model.float().eval()
    classes = {int(index): str(name) for index, name in model.names.items()}
    if set(classes) != {0, 1}:
        raise ValueError("Unexpected hard-hat class IDs.")
    stride = int(model.stride.max())
    model = model.to(device)
    letterbox = LetterBox(new_shape=(640, 640), auto=True, stride=stride)

    def prepare(path):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read image: {path}")
        resized = letterbox(image=image)
        array = np.ascontiguousarray(resized[..., ::-1].transpose((2, 0, 1)))
        return torch.from_numpy(array).unsqueeze(0).float().div(255), (resized.shape[:2], image.shape[:2])

    def decode(raw, transform, image):
        model_shape, original_shape = transform
        rows = non_max_suppression(raw.detach().cpu() if torch.is_tensor(raw) else raw[0].detach().cpu(),
                                   conf_thres=.001, iou_thres=.7, max_det=300, nc=len(classes))[0]
        rows[:, :4] = scale_boxes(model_shape, rows[:, :4], original_shape)
        return ((int(row[5]), row[:4], row[4]) for row in rows.tolist())

    return model, classes, prepare, decode
