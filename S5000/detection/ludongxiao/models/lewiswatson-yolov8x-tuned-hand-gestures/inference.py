"""Time synchronized FP32 hand-gesture detection on one MTT S5000 device."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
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
NMS_IOU = 0.7
MAX_DET = 300


def load_image(data, record, letterbox):
    image = cv2.imread(str(data / "images" / record["file_name"]), cv2.IMREAD_COLOR)
    assert image.shape[:2] == (record["height"], record["width"]), record["file_name"]
    padded = letterbox(image=image)
    chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
    return torch.from_numpy(chw).unsqueeze(0).to(DEVICE, dtype=torch.float32).div_(255)


@torch.inference_mode()
def predict(data, truth, output):
    images = truth["images"]
    cv2.setNumThreads(1)
    torch.musa.set_device(DEVICE)
    torch.set_float32_matmul_precision("highest")
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False
    checkpoint = YOLO(MODEL_DIR / "weights/best.pt", task="detect")
    category_ids = {row["name"]: row["id"] for row in truth["categories"]}
    categories = [row["name"] for row in truth["categories"] if row["id"] != 0]
    assert list(checkpoint.names.values()) == categories
    model = checkpoint.model.float().eval().fuse(verbose=False).to(DEVICE)

    letterbox = LetterBox(new_shape=(IMAGE_SIZE, IMAGE_SIZE), auto=True, stride=int(model.stride.max()))
    first = load_image(data, images[0], letterbox)
    for _ in range(WARMUP):
        model(first)
    physical_gpu = os.environ["MUSA_VISIBLE_DEVICES"]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "prediction_records.jsonl").open("w") as stream:
        for index, record in enumerate(images, 1):
            pixels = load_image(data, record, letterbox)
            torch.musa.synchronize(DEVICE)
            started = perf_counter()
            raw = model(pixels)[0]
            torch.musa.synchronize(DEVICE)
            seconds = perf_counter() - started
            boxes, = non_max_suppression(
                raw.cpu(), conf_thres=CONFIDENCE, iou_thres=NMS_IOU, max_det=MAX_DET,
            )
            scale_boxes(pixels.shape[-2:], boxes[:, :4], (record["height"], record["width"]))
            detections = [
                dict(image_id=record["id"], category_id=category_ids[checkpoint.names[int(label)]], score=score,
                     bbox=[left, top, right - left, bottom - top])
                for left, top, right, bottom, score, label in boxes.tolist()
            ]
            stream.write(json.dumps(dict(image_id=record["id"], file_name=record["file_name"],
                forward_seconds=seconds, physical_device=physical_gpu, detections=detections),
                allow_nan=False, separators=(",", ":")) + "\n")
            if index == 1 or index % 100 == 0 or index == len(images):
                print(f"MUSA {physical_gpu}: {index}/{len(images)}", flush=True)
    settings = dict(device=torch.musa.get_device_name(DEVICE), physical_device=physical_gpu,
        batch_size=1, dtype="float32", imgsz=IMAGE_SIZE, rect=True, confidence=CONFIDENCE,
        nms_iou=NMS_IOU, max_detections=MAX_DET, warmup_images=WARMUP,
        class_agnostic_nms=False, augment=False, nms_device="cpu", torch=torch.__version__, ultralytics=__version__)
    (output / "inference_settings.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    truth = json.loads((args.dataset / "annotations.json").read_bytes())
    predict(args.dataset, truth, args.output)
