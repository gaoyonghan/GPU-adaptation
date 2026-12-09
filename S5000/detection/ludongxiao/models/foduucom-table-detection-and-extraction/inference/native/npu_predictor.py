import torch
import torchvision  # Loads the torchvision::nms schema used by Ultralytics.


def ascend_nms(boxes, scores, iou_threshold):
    # Keep torchvision's exact threshold and score ordering semantics.
    return torchvision.ops.nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)


# Preserve the upstream candidate filtering, ordering, max_det and scaling.
# Replace only the torchvision NMS kernel for NPU tensors.
_NMS_LIBRARY = torch.library.Library("torchvision", "IMPL", "PrivateUse1")
_NMS_LIBRARY.impl("nms", ascend_nms)


from ultralytics.models.yolo.segment import SegmentationPredictor
from npu_runtime import ForwardTiming


class AscendPredictor(SegmentationPredictor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.timing = ForwardTiming()

    def inference(self, im, *args, **kwargs):
        if im.device != torch.device("musa:0") or im.dtype != torch.float32:
            raise RuntimeError(f"Unexpected input: {im.device}, {im.dtype}")
        return self.timing.call(super().inference, im, *args, **kwargs)
