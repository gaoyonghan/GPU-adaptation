"""Ascend device selection and synchronized timing for the PyTorch predictor."""
import time

import torch
import torch_npu  # Registers the NPU device with PyTorch.
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionPredictor
import torchvision  # Loads the torchvision::nms schema used by Ultralytics.


def ascend_nms(boxes, scores, iou_threshold):
    if boxes.shape[0] == 0:
        return torch.empty((0,), device=boxes.device, dtype=torch.int64)

    indices, count = torch_npu.npu_nms_v4(
        boxes, scores, len(boxes), boxes.new_tensor(iou_threshold),
        scores.new_tensor(float("-inf")), pad_to_max_output_size=True,
    )
    return indices[:int(count.item())].to(torch.int64)


# Preserve the upstream candidate filtering, ordering, max_det and scaling.
# Replace only the torchvision NMS kernel for NPU tensors.
_NMS_LIBRARY = torch.library.Library("torchvision", "IMPL", "PrivateUse1")
_NMS_LIBRARY.impl("nms", ascend_nms)


def device():
    target = torch.device("npu:0")
    if not torch.npu.is_available():
        raise RuntimeError("Ascend device npu:0 is unavailable.")
    torch.npu.set_device(target)
    torch.npu.conv.allow_hf32 = False
    torch.npu.matmul.allow_hf32 = False
    return target


class AscendPredictor(DetectionPredictor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.forward_seconds = []

    def inference(self, im, *args, **kwargs):
        if im.device != torch.device("npu:0") or im.dtype != torch.float32:
            raise RuntimeError(f"Unexpected detection input: {im.device}, {im.dtype}")
        if next(self.model.model.parameters()).device != im.device:
            raise RuntimeError("Model weights and input are on different devices.")
        torch.npu.synchronize(im.device)
        start = time.perf_counter()
        result = super().inference(im, *args, **kwargs)
        torch.npu.synchronize(im.device)
        self.forward_seconds.append(time.perf_counter() - start)
        return result


def create_model(weights):
    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = YOLO(str(weights))
    if list(model.names.values()) != ["face"]:
        raise ValueError(f"Unexpected classes: {model.names}")
    return model, AscendPredictor
