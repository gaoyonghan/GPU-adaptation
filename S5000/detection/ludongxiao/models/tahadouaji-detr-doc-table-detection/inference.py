"""Run one shard of ICDAR cTDaR table detection on MUSA."""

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
from transformers import DetrConfig, DetrForObjectDetection, DetrImageProcessor
from transformers import __version__ as transformers_version


MODEL_DIR = Path(__file__).resolve().parent
WEIGHTS = MODEL_DIR / "weights"
DATASET = MODEL_DIR.parents[3] / "dataset/icdar2019_ctdar_tracka_test"
MODEL = "TahaDouaji/detr-doc-table-detection"
REVISION = "14ed1f62a7b71629c187634e565d7abe3273b2c6"
WEIGHT_SHA = "3ff889d5b3492bc510eaf4611cb9c7cb748be365b285689c961fd67413ba8acd"
WARMUP = 20


def load_model(device):
    config = DetrConfig.from_pretrained(WEIGHTS, local_files_only=True)
    config.use_timm_backbone = True
    config.use_pretrained_backbone = False
    model, loading = DetrForObjectDetection.from_pretrained(
        WEIGHTS, config=config, use_safetensors=True, local_files_only=True,
        attn_implementation="eager", torch_dtype=torch.float32, output_loading_info=True,
    )
    # Frozen BatchNorm consumes saved statistics and discards training batch counters.
    loading["unexpected_keys"] = [
        name for name in loading["unexpected_keys"] if not name.endswith(".num_batches_tracked")
    ]
    assert not any(loading.values()), loading
    processor = DetrImageProcessor.from_pretrained(WEIGHTS, local_files_only=True)
    return processor, model.eval().to(device)


def predict(processor, output, page, label_mapping):
    raw = SimpleNamespace(logits=output.logits.cpu(), pred_boxes=output.pred_boxes.cpu())
    result = processor.post_process_object_detection(
        raw, threshold=0.0, target_sizes=[(page["height"], page["width"])],
    )[0]
    return [
        dict(image_id=page["id"], category_id=label_mapping[label], score=score,
             bbox=[left, top, right - left, bottom - top])
        for (left, top, right, bottom), label, score in zip(
            result["boxes"].tolist(), result["labels"].tolist(), result["scores"].tolist()
        )
    ]


def run_shard(args):
    truth = json.loads((DATASET / "annotations.json").read_bytes())
    pages = truth["images"][args.shard_index::args.shards][:args.limit]
    device = torch.device("musa:0")
    torch.set_float32_matmul_precision("highest")
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    processor, model = load_model(device)
    categories = {row["name"]: row["id"] for row in truth["categories"]}
    label_mapping = {label: categories[name] for label, name in model.config.id2label.items()}
    physical = os.environ.get("MUSA_VISIBLE_DEVICES", "0")
    args.output.mkdir()
    info = dict(
        model=MODEL, revision=REVISION, weight_sha256=WEIGHT_SHA, transformers=transformers_version,
        torch=torch.__version__, device=torch.musa.get_device_name(device), physical_device=physical,
        dtype="float32", tf32=False, batch_size=1, warmup=args.warmup, processor=processor.to_dict(),
        model_labels=model.config.id2label, category_mapping=label_mapping, score_threshold=0.0,
        num_queries=model.config.num_queries, attention="eager",
    )
    (args.output / "model_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    with (
        torch.inference_mode(),
        (args.output / "forward_timings.csv").open("w", newline="", encoding="utf-8") as timing_stream,
        (args.output / "predictions.jsonl").open("w", encoding="utf-8") as prediction_stream,
    ):
        timings = csv.writer(timing_stream)
        timings.writerow(["image_id", "file_name", "input_height", "input_width", "forward_seconds", "physical_device"])
        for index, page in enumerate(pages, 1):
            with Image.open(DATASET / "images" / page["file_name"]) as image:
                inputs = processor(images=image.convert("RGB"), return_tensors="pt").to(device)
            if index == 1:
                for _ in range(args.warmup):
                    model(**inputs)
            torch.musa.synchronize(device)
            start = perf_counter()
            output = model(**inputs)
            torch.musa.synchronize(device)
            elapsed = perf_counter() - start

            height, width = inputs.pixel_values.shape[-2:]
            timings.writerow([page["id"], page["file_name"], height, width, elapsed, physical])
            batch = predict(processor, output, page, label_mapping)
            prediction_stream.write(json.dumps(batch, separators=(",", ":"), allow_nan=False) + "\n")
            if index == 1 or index % 50 == 0 or index == len(pages):
                print(f"MUSA device {physical}: {index}/{len(pages)} pages", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    run_shard(parser.parse_args())
