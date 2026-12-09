"""Compute the VisDrone ignored-region mask and the box overlap test."""

import cv2
import numpy as np

NAMES = ("pedestrian", "people", "bicycle", "car", "van", "truck",
         "tricycle", "awning-tricycle", "bus", "motor")


def keep_boxes(boxes, regions, height, width):
    """Apply the dataset toolkit's integer box-overlap rule to xywh boxes."""
    if not len(boxes) or not regions:
        return np.ones(len(boxes), dtype=bool)
    mask = np.zeros((height, width), dtype=np.uint8)
    for px, py, pw, ph in regions:
        x, y, w, h = (max(1, value) for value in (px, py, pw, ph))
        mask[y - 1 : min(height, y + h), x - 1 : min(width, x + w)] = 1
    integral = cv2.integral(mask, sdepth=cv2.CV_32S)
    coords = np.maximum(1, np.floor(np.asarray(boxes) + 0.5)).astype(np.int64)
    x, y, box_width, box_height = coords.T
    x = np.minimum(x, width)
    y = np.minimum(y, height)
    right = np.minimum(x + box_width, width)
    bottom = np.minimum(y + box_height, height)
    common = integral[y, x] + integral[bottom, right] - integral[y, right] - integral[bottom, x]
    return 2 * common < box_width * box_height
