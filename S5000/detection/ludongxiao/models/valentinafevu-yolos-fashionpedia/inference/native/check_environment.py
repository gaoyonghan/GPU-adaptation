#!/usr/bin/env python3
"""Check the YOLOS inference packages and run a small Ascend operation."""

import json

import torch
from pyarrow import parquet  # noqa: F401
from pycocotools import cocoeval  # noqa: F401
from transformers import AutoImageProcessor, AutoModelForObjectDetection  # noqa: F401

from npu_runtime import device
from run_model import runtime_versions


def main():
    target = device()
    result = (torch.ones(2, dtype=torch.float32, device=target) + 1).cpu().tolist()
    if result != [2.0, 2.0]:
        raise RuntimeError(f"NPU operation returned unexpected values: {result}")
    print(json.dumps({
        "status": "environment_ready",
        "device": str(target),
        "device_name": torch.musa.get_device_name(target),
        "versions": runtime_versions(),
    }, indent=2))


if __name__ == "__main__":
    main()
