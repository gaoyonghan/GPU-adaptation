"""把模型的输出整理为公共推理流程使用的预测结构。"""

import numpy as np

from .dataset import Prediction


def binary_prediction(probability, threshold, seconds, **metadata):
    """按阈值将前景概率转换为二值掩码，并保存原始概率和计时。"""
    probability = np.asarray(probability, dtype=np.float32)
    if probability.ndim < 2 or not np.isfinite(probability).all():
        raise ValueError("Native probability must be a finite image or volume")
    return Prediction(
        semantic=(probability >= threshold).astype(np.uint8),
        forward_seconds=float(seconds),
        metadata={
            "native_probability": probability,
            "binary_threshold": float(threshold),
            "ap_supported": False,
            "ap_reason": "native_model_has_no_instance_predictions",
            "instance_ap_reason": "native_model_has_no_instance_predictions",
            **metadata,
        },
    )
