"""Benchmark the published YOLOv12n detector on archived Anti-UAV validation frames."""

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter
from types import MethodType

import cv2
import numpy as np
import torch
import torch_musa
import torchvision
from torch import nn
from torch.nn.functional import scaled_dot_product_attention

MODEL_DIR = Path(__file__).resolve().parent
PROJECT = MODEL_DIR.parents[3]
DATASET = PROJECT / "dataset/antiuav-track3"
UPSTREAM = MODEL_DIR / "sources/BoT-SORT"
sys.path.insert(0, str(UPSTREAM / "yolov12"))

from ultralytics.data.augment import LetterBox
from ultralytics.nn.modules import block_v1
from ultralytics.nn.modules.conv import Concat, Conv, DWConv
from ultralytics.nn.modules.head import Detect
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import IterableSimpleNamespace
from ultralytics.utils.loss import BboxLoss, DFLoss, v8DetectionLoss
from ultralytics.utils.ops import non_max_suppression, scale_boxes
from ultralytics.utils.tal import TaskAlignedAssigner

WEIGHTS = MODEL_DIR / "weights/MOT_yolov12n.pt"
SIZE = 1600
CONFIDENCE = 0.001


def area_attention(self, inputs):
    """Use the checkpoint's original qkv layout with PyTorch SDPA on MUSA."""
    batch, channels, height, width = inputs.shape
    tokens = height * width // self.area
    qkv = self.qkv(inputs).flatten(2).transpose(1, 2)
    qkv = qkv.reshape(batch * self.area, tokens, self.num_heads, self.head_dim * 3)
    query, key, value = qkv.chunk(3, dim=-1)
    output = scaled_dot_product_attention(
        query.transpose(1, 2).contiguous(),
        key.transpose(1, 2).contiguous(),
        value.transpose(1, 2).contiguous(),
    ).transpose(1, 2)
    output = output.reshape(batch, height, width, channels).permute(0, 3, 1, 2)
    value = value.reshape(batch, height, width, channels).permute(0, 3, 1, 2)
    return self.proj(output + self.pe(value))


def load_detector(device):
    names = ["A2C2f", "AAttn", "ABlock", "Bottleneck", "C3k", "C3k2", "DFL"]
    checkpoint_types = [(getattr(block_v1, name), f"ultralytics.nn.modules.block.{name}")
                        for name in names]
    checkpoint_types += [
        Concat, Conv, DWConv, Detect, DetectionModel, IterableSimpleNamespace, BboxLoss, DFLoss,
        v8DetectionLoss, TaskAlignedAssigner, nn.SiLU, nn.BatchNorm2d, nn.ModuleList, nn.Sequential,
        nn.Conv2d, nn.Identity, nn.BCEWithLogitsLoss, nn.Upsample, np.dtype, np.dtypes.Float64DType,
        np.core.multiarray.scalar, set,
    ]
    with torch.serialization.safe_globals(checkpoint_types):
        checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    detector = (checkpoint.get("ema") or checkpoint["model"]).eval().float()
    detector.fuse(verbose=False)
    if device.type == "musa":
        for module in detector.modules():
            if isinstance(module, block_v1.AAttn):
                module.forward = MethodType(area_attention, module)
    return detector.to(device)


def configure_torch():
    torch.set_float32_matmul_precision("highest")
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    cv2.setNumThreads(1)


def infer_frames(detector, device, dataset, images, output, warmup):
    letterbox = LetterBox(new_shape=(SIZE, SIZE), auto=True, stride=int(detector.stride.max()))
    synchronize = torch.musa.synchronize if device.type == "musa" else torch.cpu.synchronize
    with torch.inference_mode(), (output / "forward_timings.csv").open("w", newline="") as stream, (
        output / "detections.jsonl"
    ).open("w") as prediction_stream:
        timings = csv.writer(stream)
        timings.writerow(["image_id", "file_name", "forward_seconds"])
        for index, image in enumerate(images, 1):
            original = cv2.imread(str(dataset / "images" / image["file_name"]), cv2.IMREAD_COLOR)
            padded = letterbox(image=original)
            rgb = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
            inputs = torch.from_numpy(rgb).unsqueeze(0).to(device=device, dtype=torch.float32).div_(255)
            if index == 1:
                for _ in range(warmup):
                    detector(inputs)
            synchronize(device)
            start = perf_counter()
            prediction, _ = detector(inputs)
            synchronize(device)
            elapsed = perf_counter() - start
            timings.writerow([image["id"], image["file_name"], elapsed])
            boxes, = non_max_suppression(prediction.cpu(), conf_thres=CONFIDENCE,
                                         iou_thres=0.7, max_det=300, multi_label=True)
            scale_boxes(padded.shape[:2], boxes[:, :4], original.shape[:2])
            for x1, y1, x2, y2, score, _ in boxes.tolist():
                if x2 > x1 and y2 > y1:
                    record = dict(image_id=image["id"], category_id=1,
                                  bbox=[x1, y1, x2-x1, y2-y1], score=score)
                    prediction_stream.write(json.dumps(record, separators=(",", ":")) + "\n")
            if index == 1 or index % 500 == 0 or index == len(images):
                print(f"{device}: {index}/{len(images)} frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()
    configure_torch()
    device = torch.device(args.device)
    detector = load_detector(device)
    images = json.loads((DATASET / "annotations/instances_val.json").read_text())["images"]
    args.output.mkdir(parents=True)
    infer_frames(detector, device, DATASET, images[args.start:args.stop], args.output, args.warmup)


if __name__ == "__main__":
    main()
