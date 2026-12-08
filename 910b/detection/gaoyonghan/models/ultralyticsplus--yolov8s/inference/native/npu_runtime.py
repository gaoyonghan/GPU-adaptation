"""Ascend device initialization for the detection runner."""

import torch
import torch_npu  # Registers the torch.npu backend.


def device():
    target = torch.device("npu:0")
    if not torch.npu.is_available():
        raise RuntimeError("Ascend device npu:0 is unavailable.")
    torch.npu.set_device(target)
    torch.npu.conv.allow_hf32 = False
    torch.npu.matmul.allow_hf32 = False
    return target


def register_nms():
    """Use torchvision's original FP32 NMS on CPU for NPU tensors."""
    import torchvision

    def nms(boxes, scores, iou_threshold):
        return torchvision.ops.nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)

    library = torch.library.Library("torchvision", "IMPL", "PrivateUse1")
    library.impl("nms", nms)
    return library
