"""Preserve Ultralytics detection preprocessing and postprocessing on Ascend."""
import time

import torch
import torch_musa
import torchvision  # Loads the torchvision NMS operator schema.
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionPredictor

DEVICE = torch.device("musa:0")


def ascend_nms(boxes, scores, iou_threshold):
    return torchvision.ops.nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)


_NMS = torch.library.Library("torchvision", "IMPL", "PrivateUse1")
_NMS.impl("nms", ascend_nms)


class AscendPredictor(DetectionPredictor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.forward_seconds = []

    def inference(self, im, *args, **kwargs):
        if im.device != DEVICE or im.dtype != torch.float32:
            raise RuntimeError(f"Unexpected model input: {im.device}, {im.dtype}")
        if next(self.model.model.parameters()).device != DEVICE:
            raise RuntimeError("The model parameters must be on musa:0.")
        torch.musa.synchronize(DEVICE)
        start = time.perf_counter()
        result = super().inference(im, *args, **kwargs)
        torch.musa.synchronize(DEVICE)
        self.forward_seconds.append(time.perf_counter() - start)
        return result


def create_predictor(weight, protocol):
    if weight.suffix != ".pt":
        raise ValueError("Expected the official PyTorch signature checkpoint.")
    if not weight.is_file():
        raise FileNotFoundError(weight)
    if not torch.musa.is_available():
        raise RuntimeError("Ascend device musa:0 is unavailable.")
    torch.musa.set_device(DEVICE)
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False

    model = YOLO(str(weight))
    names = {int(key): str(value) for key, value in model.names.items()}
    if list(names.values()) != ["signature"]:
        raise ValueError(f"Unexpected checkpoint classes: {names}")
    timings = []

    def predict(image):
        result, = model.predict(
            source=image, predictor=AscendPredictor, imgsz=protocol["input_size"],
            conf=protocol["score_threshold"], iou=protocol["nms_iou"],
            max_det=protocol["max_detections"], device=DEVICE, half=False,
            rect=True, verbose=False,
        )
        timings.append(model.predictor.forward_seconds[-1])
        if result.boxes is None:
            return []
        boxes = result.boxes.data.detach().cpu().tolist()
        return [(row[:4], row[4], int(row[5])) for row in boxes]

    return names, predict, timings
