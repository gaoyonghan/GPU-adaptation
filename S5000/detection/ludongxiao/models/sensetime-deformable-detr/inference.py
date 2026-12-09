"""Run a COCO val2017 shard with the published SenseTime Deformable DETR."""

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
from transformers import DeformableDetrConfig, DeformableDetrForObjectDetection, DeformableDetrImageProcessor
from transformers import __version__ as transformers_version


MODEL_DIR = Path(__file__).resolve().parent
WEIGHTS = MODEL_DIR / "weights"
DATASET = MODEL_DIR.parents[3] / "dataset/coco2017"
MODEL = "SenseTime/deformable-detr"
REVISION = "83ecd26945199939cb82806f988debdb71e6f43e"
WEIGHT_SHA = "caf1e3e61283c6ce35cd2d9adaa7033cf40997d4dfe434003bcdb9085cc8cf9b"
TOP_K = 100
WARMUP = 20


def load_model(device):
    processor = DeformableDetrImageProcessor.from_pretrained(WEIGHTS, local_files_only=True)
    config = DeformableDetrConfig.from_pretrained(WEIGHTS, local_files_only=True)
    config.use_timm_backbone = True
    config.use_pretrained_backbone = False
    config.disable_custom_kernels = True
    model, loading = DeformableDetrForObjectDetection.from_pretrained(
        WEIGHTS, config=config, use_safetensors=True, local_files_only=True,
        attn_implementation="eager", torch_dtype=torch.float32, output_loading_info=True,
    )
    # Frozen BatchNorm uses the stored statistics and has no training batch counter.
    loading["unexpected_keys"] = [
        key for key in loading["unexpected_keys"] if not key.endswith(".num_batches_tracked")
    ]
    assert not any(loading.values()), loading
    return processor, model.eval().to(device)


def category_mapping(config, categories):
    mappings = {label: name for label, name in config.id2label.items() if name != "N/A"}
    assert mappings == {item["id"]: item["name"] for item in categories}, "Checkpoint labels differ from COCO IDs"
    return mappings


def predict(processor, output, image, categories):
    raw = SimpleNamespace(logits=output.logits.cpu(), pred_boxes=output.pred_boxes.cpu())
    native = processor.post_process_object_detection(
        raw, threshold=0.0, target_sizes=[(image["height"], image["width"])], top_k=TOP_K,
    )[0]
    return [
        dict(image_id=image["id"], category_id=label, score=score, bbox=[x1, y1, x2 - x1, y2 - y1])
        for (x1, y1, x2, y2), label, score in zip(
            native["boxes"].tolist(), native["labels"].tolist(), native["scores"].tolist()
        )
        if label in categories
    ]


def run_shard(args):
    truth = json.loads((DATASET / "annotations/instances_val2017.json").read_bytes())
    images = sorted(truth["images"], key=lambda image: image["id"])[args.shard_index::args.shards][:args.limit]
    device = torch.device("musa:0")
    torch.set_float32_matmul_precision("highest")
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    processor, model = load_model(device)
    categories = category_mapping(model.config, truth["categories"])
    physical_device = os.environ.get("MUSA_VISIBLE_DEVICES", "0")

    args.output.mkdir()
    info = dict(
        model=MODEL, revision=REVISION, weight_sha256=WEIGHT_SHA, backbone=model.config.backbone,
        two_stage=model.config.two_stage, queries=model.config.num_queries,
        attention="eager with native PyTorch multiscale grid_sample",
        processor=processor.to_dict(), category_ids=sorted(categories),
        top_k=TOP_K, score_threshold=0.0, transformers=transformers_version, torch=torch.__version__,
        device=torch.musa.get_device_name(device), physical_device=physical_device,
        batch_size=1, warmup=args.warmup, dtype="float32", tf32=False,
    )
    (args.output / "model_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    with (
        torch.inference_mode(),
        (args.output / "forward_timings.csv").open("w", newline="", encoding="utf-8") as latency,
        (args.output / "predictions.jsonl").open("w", encoding="utf-8") as results,
    ):
        timings = csv.writer(latency)
        timings.writerow(["image_id", "file_name", "input_height", "input_width", "forward_seconds", "physical_device"])
        for index, image in enumerate(images, 1):
            with Image.open(DATASET / "val2017" / image["file_name"]) as source:
                assert source.size == (image["width"], image["height"]), image["file_name"]
                inputs = processor(images=source.convert("RGB"), return_tensors="pt").to(device)
            if index == 1:
                for _ in range(args.warmup):
                    model(**inputs)
            torch.musa.synchronize(device)
            start = perf_counter()
            output = model(**inputs)
            torch.musa.synchronize(device)
            elapsed = perf_counter() - start

            height, width = inputs["pixel_values"].shape[-2:]
            timings.writerow([image["id"], image["file_name"], height, width, elapsed, physical_device])
            batch = predict(processor, output, image, categories)
            results.write(json.dumps(batch, separators=(",", ":"), allow_nan=False) + "\n")
            if index == 1 or index % 100 == 0 or index == len(images):
                print(f"MUSA device {physical_device}: {index}/{len(images)} images", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    run_shard(parser.parse_args())
