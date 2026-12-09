"""Ascend device initialization for the detection runner."""

import torch
import torch_musa  # Registers the torch.musa backend.


def device():
    target = torch.device("musa:0")
    if not torch.musa.is_available():
        raise RuntimeError("Ascend device musa:0 is unavailable.")
    torch.musa.set_device(target)
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    return target


def register_nms():
    """Use torchvision's original FP32 NMS on CPU for NPU tensors."""
    import torchvision

    def nms(boxes, scores, iou_threshold):
        return torchvision.ops.nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)

    library = torch.library.Library("torchvision", "IMPL", "PrivateUse1")
    library.impl("nms", nms)
    return library
