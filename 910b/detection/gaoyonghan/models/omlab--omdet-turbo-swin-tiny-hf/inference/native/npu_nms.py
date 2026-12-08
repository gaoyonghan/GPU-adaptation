"""Register the Ascend kernel for Ultralytics torchvision NMS."""
import torch
import torch_npu
import torchvision

_LIBRARY = torch.library.Library("torchvision", "IMPL", "PrivateUse1")


def nms(boxes, scores, iou_threshold):
    if len(boxes) == 0:
        return torch.empty(0, dtype=torch.int64, device=boxes.device)
    kept, count = torch_npu.npu_nms_v4(
        boxes, scores, len(boxes), boxes.new_tensor(iou_threshold),
        scores.new_tensor(float("-inf")), pad_to_max_output_size=True,
    )
    return kept[:int(count.item())].to(torch.int64)


def register_nms():
    _LIBRARY.impl("nms", nms)
