"""Run a COCO val2017 shard with the published RT-DETR image processor and weights."""

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from PIL import Image
import torch
import torch_musa
from transformers import AutoModelForObjectDetection, RTDetrImageProcessor, __version__ as transformers_version


CATEGORY_ALIASES = {
    "motorbike": "motorcycle",
    "aeroplane": "airplane",
    "sofa": "couch",
    "pottedplant": "potted plant",
    "diningtable": "dining table",
    "tvmonitor": "tv",
}
THRESHOLD = 0.0
WARMUP = 20


def load_model(weights, device):
    processor = RTDetrImageProcessor.from_pretrained(weights, local_files_only=True)
    model, loading = AutoModelForObjectDetection.from_pretrained(
        weights, local_files_only=True, use_safetensors=True, torch_dtype=torch.float32,
        attn_implementation="eager", output_loading_info=True,
    )
    assert not any(loading.values()), loading
    return processor, model.eval().to(device)


def coco_category_ids(config, categories):
    ordered = sorted(categories, key=lambda row: row["id"])
    native_names = [config.id2label[index] for index in range(config.num_labels)]
    names = [CATEGORY_ALIASES.get(name, name) for name in native_names]
    assert names == [row["name"] for row in ordered], "Checkpoint labels differ from COCO category order"
    return [row["id"] for row in ordered]


def decode(processor, output, image, category_ids, use_focal_loss):
    boxes_and_logits = SimpleNamespace(logits=output.logits.cpu(), pred_boxes=output.pred_boxes.cpu())
    result = processor.post_process_object_detection(
        boxes_and_logits, threshold=THRESHOLD, target_sizes=[(image["height"], image["width"])],
        use_focal_loss=use_focal_loss,
    )[0]
    return [
        dict(image_id=image["id"], category_id=category_ids[label], score=score,
             bbox=[x1, y1, x2 - x1, y2 - y1])
        for (x1, y1, x2, y2), label, score in zip(
            result["boxes"].tolist(), result["labels"].tolist(), result["scores"].tolist()
        )
    ]


def run_shard(args):
    truth = json.loads((args.dataset / "annotations/instances_val2017.json").read_bytes())
    images = sorted(truth["images"], key=lambda row: row["id"])[args.shard_index::args.shards][:args.limit]
    device = torch.device("musa:0")
    torch.set_float32_matmul_precision("highest")
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    processor, model = load_model(args.model / "weights", device)
    category_ids = coco_category_ids(model.config, truth["categories"])
    physical_device = os.environ.get("MUSA_VISIBLE_DEVICES", "0")
    source = json.loads((args.model / "weights/source.json").read_bytes())
    info = dict(
        **source, model_type=model.config.model_type, transformers=transformers_version,
        torch=torch.__version__, device=torch.musa.get_device_name(device), physical_device=physical_device,
        dtype="float32", tf32=False, batch_size=1, warmup=args.warmup, image_size=processor.size,
        backbone_depths=model.config.backbone_config.depths, top_k=model.config.num_queries,
        use_focal_loss=model.config.use_focal_loss, score_threshold=THRESHOLD, category_ids=category_ids,
    )
    args.output.mkdir()
    (args.output / "model_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    with (
        torch.inference_mode(),
        (args.output / "forward_timings.csv").open("w", newline="", encoding="utf-8") as timing_stream,
        (args.output / "predictions.jsonl").open("w", encoding="utf-8") as prediction_stream,
    ):
        timings = csv.writer(timing_stream)
        timings.writerow(["image_id", "file_name", "forward_seconds", "physical_device"])
        for index, image in enumerate(images, 1):
            with Image.open(args.dataset / "val2017" / image["file_name"]) as source_image:
                assert source_image.size == (image["width"], image["height"]), image["file_name"]
                pixels = processor(images=source_image.convert("RGB"), return_tensors="pt").pixel_values.to(device)
            if index == 1:
                for _ in range(args.warmup):
                    model(pixel_values=pixels)
            torch.musa.synchronize(device)
            start = perf_counter()
            output = model(pixel_values=pixels)
            torch.musa.synchronize(device)
            elapsed = perf_counter() - start

            timings.writerow([image["id"], image["file_name"], elapsed, physical_device])
            batch = decode(processor, output, image, category_ids, model.config.use_focal_loss)
            prediction_stream.write(json.dumps(batch, separators=(",", ":"), allow_nan=False) + "\n")
            if index == 1 or index % 250 == 0 or index == len(images):
                print(f"MUSA device {physical_device}: {index}/{len(images)} images", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    run_shard(parser.parse_args())
