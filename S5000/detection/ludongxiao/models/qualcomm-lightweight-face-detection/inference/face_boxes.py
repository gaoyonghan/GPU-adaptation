"""WIDER FACE input and bbox decoding based on Qualcomm's v0.68.0 evaluator."""

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.ops import nms


INPUT_HEIGHT, INPUT_WIDTH = 480, 640
LUMA = np.array([0.2125, 0.7154, 0.0721], dtype=np.float32)
STRIDE = 8
TOP_K = 2000
SCORE_THRESHOLD = 0.001
NMS_IOU = 0.2


def prepare_image(path):
    with Image.open(path) as image:
        width, height = image.size
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    grayscale = (rgb @ LUMA) / np.float32(255)
    tensor = torch.from_numpy(grayscale)[None, None]

    scale = min(INPUT_HEIGHT / height, INPUT_WIDTH / width)
    scaled_height, scaled_width = int(height * scale), int(width * scale)
    resized = F.interpolate(tensor, (scaled_height, scaled_width), mode="bilinear", align_corners=False)
    vertical_padding = INPUT_HEIGHT - scaled_height
    horizontal_padding = INPUT_WIDTH - scaled_width
    top, left = vertical_padding // 2, horizontal_padding // 2
    padded = F.pad(resized, (left, horizontal_padding - left, top, vertical_padding - top))
    return padded, scale, (left, top), (width, height)


def decode_boxes(heatmap, distances):
    heatmap = heatmap.sigmoid()
    is_peak = heatmap == F.max_pool2d(heatmap, kernel_size=3, stride=1, padding=1)
    scores, positions = (heatmap * is_peak).flatten().topk(TOP_K)
    accepted = scores >= SCORE_THRESHOLD
    scores = scores[accepted]
    positions = positions[accepted]

    grid_width = heatmap.shape[-1]
    y, x = positions // grid_width, positions % grid_width
    centers = torch.stack((x, y, x, y), dim=1)
    offsets = distances[0].flatten(1)[:, positions].T.to(torch.float64)
    offsets[:, :2] *= -1
    corners = STRIDE * (centers + offsets)
    first, last = corners[:, :2], corners[:, 2:]
    boxes = torch.cat((torch.minimum(first, last), torch.maximum(first, last)), dim=1)

    # Qualcomm's IoU includes the right and bottom pixels.
    inclusive_boxes = boxes + boxes.new_tensor([0, 0, 1, 1])
    keep = nms(inclusive_boxes, scores.to(boxes.dtype), NMS_IOU)
    return boxes[keep], scores[keep]


def restore_boxes(boxes, scores, scale, padding, original_size):
    pad_left, pad_top = padding
    width, height = original_size
    for (x1, y1, x2, y2), score in zip(boxes.tolist(), scores.tolist()):
        box_width, box_height = x2 - x1 + 1, y2 - y1 + 1
        left, top = max(0, int(x1)), max(0, int(y1))
        right = min(INPUT_WIDTH - 1, int(x1 + box_width))
        bottom = min(INPUT_HEIGHT - 1, int(y1 + box_height))

        # Keep the evaluator's 10% expansion when it fits in the padded image.
        pixel_width, pixel_height = int(box_width), int(box_height)
        expanded_left = left - int(pixel_width * 0.05)
        expanded_top = top - int(pixel_height * 0.05)
        expanded_right = expanded_left + int(pixel_width * 1.1) - 1
        expanded_bottom = expanded_top + int(pixel_height * 1.1) - 1
        if (
            0 <= expanded_left and expanded_right < INPUT_WIDTH
            and 0 <= expanded_top and expanded_bottom < INPUT_HEIGHT
        ):
            left, top, right, bottom = expanded_left, expanded_top, expanded_right, expanded_bottom

        left = max(0.0, (left - pad_left) / scale)
        top = max(0.0, (top - pad_top) / scale)
        right = min(width, (right - pad_left) / scale)
        bottom = min(height, (bottom - pad_top) / scale)
        if right > left and bottom > top:
            yield [left, top, right - left, bottom - top], score
