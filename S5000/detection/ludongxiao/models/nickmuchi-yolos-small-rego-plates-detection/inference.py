"""Time YOLOS forward on S5000 and export the native license-plate detections."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from PIL import Image
import torch
import torch_musa
from transformers import YolosForObjectDetection, YolosImageProcessor, __version__

WEIGHTS = Path(__file__).resolve().parent / "weights"
DEVICE = torch.device("musa:0")
WARMUP = 5
SCORE_THRESHOLD = 0.0


@torch.inference_mode()
def predict(dataset, output):
    torch.musa.set_device(DEVICE)
    torch.set_float32_matmul_precision("highest")
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False

    processor = YolosImageProcessor.from_pretrained(WEIGHTS, local_files_only=True)
    model = YolosForObjectDetection.from_pretrained(
        WEIGHTS, local_files_only=True, attn_implementation="eager",
    ).eval().to(DEVICE)
    plate_label = model.config.label2id["license-plates"]
    truth = json.loads((dataset / "annotations.json").read_bytes())
    images = truth["images"]
    plate_category = truth["categories"][0]["id"]
    physical_gpu = os.environ["MUSA_VISIBLE_DEVICES"]

    with (output / "prediction_records.jsonl").open("w") as stream:
        for index, record in enumerate(images, 1):
            with Image.open(dataset / "images" / record["file_name"]) as source:
                rgb = source.convert("RGB")
            inputs = processor(images=rgb, return_tensors="pt")["pixel_values"].to(DEVICE)
            if index == 1:
                for _ in range(WARMUP):
                    model(pixel_values=inputs)
            torch.musa.synchronize(DEVICE)
            started = perf_counter()
            raw = model(pixel_values=inputs)
            torch.musa.synchronize(DEVICE)
            elapsed = perf_counter() - started

            logits_and_boxes = SimpleNamespace(logits=raw.logits.cpu(), pred_boxes=raw.pred_boxes.cpu())
            result, = processor.post_process_object_detection(
                logits_and_boxes, threshold=SCORE_THRESHOLD, target_sizes=[(record["height"], record["width"])],
            )
            detections = []
            for box, label, score in zip(
                result["boxes"].tolist(), result["labels"].tolist(), result["scores"].tolist(),
            ):
                if label == plate_label:
                    left, top, right, bottom = box
                    detections.append({"image_id": record["id"], "category_id": plate_category,
                                       "score": score, "bbox": [left, top, right - left, bottom - top]})
            row = {"image_id": record["id"], "file_name": record["file_name"], "detections": detections,
                   "forward_seconds": elapsed, "physical_device": physical_gpu}
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            if index == 1 or index % 100 == 0 or index == len(images):
                print(f"MUSA {physical_gpu}: {index}/{len(images)}", flush=True)

    settings = {
        "device": torch.musa.get_device_name(DEVICE), "physical_device": physical_gpu,
        "batch_size": 1, "dtype": "float32", "attention": "eager", "image_size": processor.size,
        "confidence": SCORE_THRESHOLD, "warmup": WARMUP,
        "model_labels": model.config.id2label, "scoring_label": "license-plates",
        "postprocessing": "YOLOS native softmax and class selection", "postprocessing_device": "cpu",
        "torch": torch.__version__, "transformers": __version__,
    }
    (output / "inference_settings.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    predict(args.dataset, args.output)
