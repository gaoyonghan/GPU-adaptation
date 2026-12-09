"""Time synchronized FP32 vehicle detection on one MTT S5000 device."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
import torch_musa
from ultralytics import YOLO, __version__
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes


MODEL_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("musa:0")
IMAGE_SIZE = 640
WARMUP = 5
CONFIDENCE = 0.001
NMS_IOU = 0.70
MAX_DET = 300


def load_image(data, record, letterbox):
    with Image.open(data / record["file_name"]) as source:
        image = np.asarray(source.convert("RGB"))
    padded = letterbox(image=image)
    chw = np.ascontiguousarray(padded.transpose(2, 0, 1))
    pixels = torch.from_numpy(chw).unsqueeze(0).to(DEVICE, dtype=torch.float32).div_(255)
    return pixels, image.shape[:2]


@torch.inference_mode()
def predict(data, images, categories, output):
    torch.musa.set_device(DEVICE)
    torch.set_float32_matmul_precision("highest")
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False
    checkpoint = YOLO(MODEL_DIR / "weights/best.pt", task="detect")
    target_ids = {row["name"]: row["id"] for row in categories}
    assert set(checkpoint.names.values()) == set(target_ids)
    category_mapping = {model_id: target_ids[name] for model_id, name in checkpoint.names.items()}
    assert not checkpoint.model.end2end
    model = checkpoint.model.float().eval().fuse(verbose=False).to(DEVICE)

    letterbox = LetterBox(new_shape=(IMAGE_SIZE, IMAGE_SIZE), auto=True, stride=int(model.stride.max()))
    first, _ = load_image(data, images[0], letterbox)
    for _ in range(WARMUP):
        model(first)
    physical_gpu = os.environ["MUSA_VISIBLE_DEVICES"]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "prediction_records.jsonl").open("w") as stream:
        for index, record in enumerate(images, 1):
            pixels, original_shape = load_image(data, record, letterbox)
            torch.musa.synchronize(DEVICE)
            started = perf_counter()
            raw = model(pixels)[0]
            torch.musa.synchronize(DEVICE)
            seconds = perf_counter() - started
            boxes, = non_max_suppression(
                raw.cpu(), conf_thres=CONFIDENCE, iou_thres=NMS_IOU, max_det=MAX_DET,
            )
            scale_boxes(pixels.shape[-2:], boxes[:, :4], original_shape)
            detections = [
                dict(image_id=record["id"], category_id=category_mapping[int(label)], score=score,
                     bbox=[left, top, right - left, bottom - top])
                for left, top, right, bottom, score, label in boxes.tolist()
            ]
            stream.write(json.dumps(dict(image_id=record["id"], file_name=record["file_name"],
                forward_seconds=seconds, physical_device=physical_gpu, image_shape=original_shape, detections=detections),
                allow_nan=False, separators=(",", ":")) + "\n")
            if index == 1 or index % 100 == 0 or index == len(images):
                print(f"MUSA {physical_gpu}: {index}/{len(images)}", flush=True)
    settings = dict(device=torch.musa.get_device_name(DEVICE), physical_device=physical_gpu,
        batch_size=1, dtype="float32", imgsz=IMAGE_SIZE, rect=True, confidence=CONFIDENCE,
        end_to_end=False, augment=False, class_agnostic_nms=False, nms_device="cpu", nms_iou=NMS_IOU,
        max_detections=MAX_DET, warmup_per_shard=WARMUP, category_mapping=category_mapping,
        torch=torch.__version__, ultralytics=__version__)
    (output / "inference_settings.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    truth = json.loads((args.dataset / "annotations/instances_val_mv.json").read_bytes())
    predict(args.dataset, truth["images"][args.start:args.stop], truth["categories"], args.output)
