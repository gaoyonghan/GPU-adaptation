"""Register the Ascend kernel for Ultralytics torchvision NMS."""
import torch
import torch_musa
import torchvision

_LIBRARY = torch.library.Library("torchvision", "IMPL", "PrivateUse1")


def nms(boxes, scores, iou_threshold):
    return torchvision.ops.nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)


def register_nms():
    _LIBRARY.impl("nms", nms)
