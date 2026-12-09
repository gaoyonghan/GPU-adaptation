"""Build and dispatch the pinned Vis4D CPU 3D IoU implementation."""

from functools import lru_cache
import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

HERE = Path(__file__).resolve().parent
CPU_SOURCE = (
    HERE.parent / "source"
    / "_deps/vis4d_cuda_ops/src/iou_box3d/iou_box3d_cpu.cpp"
)


@lru_cache(maxsize=1)
def load_cpu_iou():
    prebuilt = os.environ.get("WILDDET3D_CPU_IOU")
    if prebuilt:
        torch.ops.load_library(prebuilt)
        return
    load(
        name="wilddet3d_cpu_iou",
        sources=[str(HERE / "m27_iou_registration.cpp"), str(CPU_SOURCE)],
        extra_cflags=["-O2"],
        with_cuda=False,
        is_python_module=False,
    )


def iou_box3d(boxes1, boxes2):
    load_cpu_iou()
    return torch.ops.wilddet3d.iou_box3d(boxes1.contiguous(), boxes2.contiguous())
