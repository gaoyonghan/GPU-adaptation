"""Supply the original torchvision NMS when the boxes are on MUSA."""
import torch
import torchvision

_LIBRARY = torch.library.Library("torchvision", "IMPL", "PrivateUse1")


def nms(boxes, scores, iou_threshold):
    return torchvision.ops.nms(boxes.cpu().float(), scores.cpu().float(), iou_threshold).to(boxes.device)


def register_nms():
    _LIBRARY.impl("nms", nms)
