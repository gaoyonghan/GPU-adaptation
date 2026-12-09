"""Run the released FODUU shelf detector on a shard of SKU-110K_fixed test."""

import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageFile
import torch
import torch_musa
from ultralytics import YOLO, __version__
from ultralytics.yolo.engine import predictor as engine
from ultralytics.yolo.utils import ops
from ultralytics.yolo.v8.detect.predict import DetectionPredictor


MODEL = Path(__file__).resolve().parent
DATA = MODEL.parents[3] / "dataset/sku110k_test"
DEVICE = torch.device("musa:0")
WARMUP = 20


class ForwardTimer:
    def __init__(self, model):
        self.samples = []
        model.register_forward_pre_hook(self.start)
        model.register_forward_hook(self.finish)

    def start(self, model, args):
        if not self.samples:
            for _ in range(WARMUP):
                model.forward(*args)
        torch.musa.synchronize(DEVICE)
        self.started = perf_counter()

    def finish(self, model, args, output):
        torch.musa.synchronize(DEVICE)
        self.samples.append(perf_counter() - self.started)


def read_image(sample):
    data = (DATA / "images" / sample["name"]).read_bytes()
    assert sha256(data).hexdigest() == sample["sha256"], sample["name"]
    # The original test release includes one known truncated JPEG.
    ImageFile.LOAD_TRUNCATED_IMAGES = sample["decoder_repair"] is not None
    with Image.open(BytesIO(data)) as image:
        assert image.size == (sample["width"], sample["height"]), sample["name"]
        return np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])


def build_predictor(output):
    torch.musa.set_device(DEVICE)
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    engine.select_device = lambda *_: DEVICE
    engine.callbacks.add_integration_callbacks = lambda _: None
    original_nms = ops.non_max_suppression

    def non_max_suppression(prediction, *args, **kwargs):
        if isinstance(prediction, (tuple, list)):
            prediction = prediction[0]
        return [result.to(DEVICE) for result in original_nms(prediction.cpu(), *args, **kwargs)]

    ops.non_max_suppression = non_max_suppression
    model = YOLO(str(MODEL / "weights/best.pt"))
    assert model.names == {0: "empty", 1: "product"} and __version__ == "8.0.43"
    options = dict(imgsz=640, conf=0.001, iou=0.7, max_det=1000, device="musa:0", half=False, augment=False,
                   agnostic_nms=False, save=False, save_txt=False, verbose=False, project=str(output),
                   name="inference", exist_ok=True)
    predictor = DetectionPredictor(overrides=options)
    predictor.setup_model(model=model.model)
    return predictor, options


def predict(output, shard, shards, limit):
    manifest = json.loads((MODEL / "dataset_manifest.json").read_bytes())
    assert len(manifest) == 2936
    selected = list(enumerate(manifest, start=1))[:limit][shard::shards]
    output.mkdir()
    predictor, options = build_predictor(output)
    timer = ForwardTimer(predictor.model)
    physical = os.environ["MUSA_VISIBLE_DEVICES"]
    metadata = dict(physical_device=physical, device=torch.musa.get_device_name(DEVICE), dtype="float32",
                    torch=torch.__version__, ultralytics=__version__, warmup=WARMUP, options=options)
    (output / "model_info.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (output / "forward_timings.csv").open("w", newline="") as timings, (output / "predictions.jsonl").open("w") as predictions:
        out = csv.writer(timings)
        out.writerow(["image_id", "file_name", "forward_seconds", "physical_device"])
        for index, (image_id, sample) in enumerate(selected, start=1):
            result = predictor(source=read_image(sample))[0]
            name = sample["name"]
            out.writerow([image_id, name, timer.samples[-1], physical])
            product = [box[:5] for box in result.boxes.data.cpu().tolist() if int(box[5]) == 1]
            predictions.write(json.dumps({"image_id": image_id, "file_name": name, "boxes": product}, allow_nan=False) + "\n")
            if index == 1 or index % 100 == 0 or index == len(selected):
                print(f"MUSA {physical}: {index}/{len(selected)}", flush=True)
    assert len(timer.samples) == len(selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    predict(args.output, args.shard, args.shards, args.limit)
