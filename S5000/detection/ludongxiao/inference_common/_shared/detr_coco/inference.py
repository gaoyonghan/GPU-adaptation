"""Run DETR object detection or segmentation checkpoints on MUSA."""

import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image
from pycocotools import mask as coco_mask
import torch
import torch_musa
from transformers import DetrConfig, DetrForObjectDetection, DetrForSegmentation, DetrImageProcessor


PROJECT = Path(__file__).resolve().parents[5]
WARMUP = 20


def load_model(weights, backend, device):
    processor = DetrImageProcessor.from_pretrained(weights, local_files_only=True)
    config = DetrConfig.from_pretrained(weights, local_files_only=True)
    if backend == "onnx":
        from onnx import load as load_onnx
        from onnx2torch import convert
        from onnx2torch.node_converters.cumsum import OnnxCumSum
        # Pass the graph in memory so shape inference can use a read-only weights directory.
        model = convert(load_onnx(weights / "onnx/model.onnx"))
        # Both opset-12 position-encoding scans omit reverse, which defaults to 0 in ONNX.
        for module in model.modules():
            if isinstance(module, OnnxCumSum):
                module.reverse = False
    else:
        config.use_timm_backbone = True
        config.use_pretrained_backbone = False
        model_class = DetrForSegmentation if backend == "segmentation" else DetrForObjectDetection
        model, loading = model_class.from_pretrained(
            weights, config=config, local_files_only=True, use_safetensors=True,
            attn_implementation="eager", output_loading_info=True,
        )
        loading["unexpected_keys"] = [key for key in loading["unexpected_keys"] if not key.endswith(".num_batches_tracked")]
        assert not any(loading.values()), loading
    return processor, model.eval().to(device), config.id2label


def box_predictions(processor, output, image, mapping):
    raw = SimpleNamespace(logits=output.logits.cpu(), pred_boxes=output.pred_boxes.cpu())
    result = processor.post_process_object_detection(
        raw, target_sizes=[(image["height"], image["width"])], threshold=0.0,
    )[0]
    return [
        dict(image_id=image["id"], category_id=mapping[label], score=score, bbox=[x1, y1, x2 - x1, y2 - y1])
        for (x1, y1, x2, y2), label, score in zip(
            result["boxes"].tolist(), result["labels"].tolist(), result["scores"].tolist()
        )
        if label in mapping
    ]


def compare_masks(processor, output, image, annotations, mapping, category_ids):
    height, width = image["height"], image["width"]
    result = processor.post_process_segmentation(
        output, target_sizes=[(height, width)], threshold=0.4, mask_threshold=0.5,
    )[0]
    predicted, target = defaultdict(list), defaultdict(list)
    for label, mask in zip(result["labels"].cpu().tolist(), result["masks"].cpu().numpy()):
        predicted[mapping[label]].append(coco_mask.encode(np.asfortranarray(mask, dtype=np.uint8)))
    for ann in annotations:
        target[ann["category_id"]].extend(coco_mask.frPyObjects(ann["segmentation"], height, width))
    empty = coco_mask.encode(np.zeros((height, width), dtype=np.uint8, order="F"))
    p_all = coco_mask.merge([rle for group in predicted.values() for rle in group] or [empty])
    t_all = coco_mask.merge([rle for group in target.values() for rle in group] or [empty])
    overlap = int(coco_mask.area(coco_mask.merge([p_all, t_all], intersect=True)))
    p_area, t_area = int(coco_mask.area(p_all)), int(coco_mask.area(t_all))
    counts = [[height * width - p_area - t_area + overlap, t_area - overlap, p_area - overlap]]
    for category in category_ids:
        p = coco_mask.merge(predicted[category] or [empty])
        t = coco_mask.merge(target[category] or [empty])
        tp = int(coco_mask.area(coco_mask.merge([p, t], intersect=True)))
        counts.append([tp, int(coco_mask.area(p)) - tp, int(coco_mask.area(t)) - tp])
    return counts


def run(args):
    source = json.loads((args.model / "weights/source.json").read_bytes())
    dataset = PROJECT / "dataset" / source["dataset_dir"]
    truth = json.loads((dataset / source["annotations"]).read_bytes())
    images = sorted(truth["images"], key=lambda row: row["id"])[args.shard::args.shards][:args.limit]
    categories = {row["name"].casefold(): row["id"] for row in truth["categories"]}
    device = torch.device("musa:0")
    torch.set_float32_matmul_precision("highest")
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False
    processor, model, labels = load_model(args.model / "weights", source["backend"], device)
    mapping = {label: categories[name.casefold()] for label, name in labels.items() if name.casefold() in categories}
    assert set(mapping.values()) == set(categories.values())
    onnx = source["backend"] == "onnx"
    segmentation = source["backend"] == "segmentation"
    by_image = defaultdict(list)
    if segmentation:
        for ann in truth["annotations"]:
            by_image[ann["image_id"]].append(ann)
    mask = torch.ones((1, 64, 64), dtype=torch.long, device=device) if onnx else None
    physical = os.environ.get("MUSA_VISIBLE_DEVICES", "0")
    info = dict(**source, physical_device=physical, device=torch.musa.get_device_name(device),
                warmup=WARMUP, batch_size=1, dtype="float32", torch=torch.__version__,
                resize=processor.size, labels=mapping)

    def forward(inputs):
        if onnx:
            return model(inputs.pixel_values, mask)
        return model(**inputs)

    args.output.mkdir()
    (args.output / "model_info.json").write_text(json.dumps(info, indent=2) + "\n")
    with (
        torch.inference_mode(),
        (args.output / "forward_timings.csv").open("w", newline="") as timing,
        (args.output / "predictions.jsonl").open("w") as predictions,
        (args.output / "pixel_counts.jsonl").open("w") as pixel_counts,
    ):
        writer = csv.writer(timing)
        writer.writerow(["image_id", "file_name", "forward_seconds", "physical_device"])
        for index, image in enumerate(images, 1):
            with Image.open(dataset / source["images_dir"] / image["file_name"]) as opened:
                inputs = processor(images=opened.convert("RGB"), return_tensors="pt").to(device)
            if index == 1:
                for _ in range(WARMUP):
                    forward(inputs)
            torch.musa.synchronize(device)
            start = perf_counter()
            result = forward(inputs)
            torch.musa.synchronize(device)
            seconds = perf_counter() - start
            writer.writerow([image["id"], image["file_name"], seconds, physical])
            if onnx:
                result = SimpleNamespace(logits=result[0], pred_boxes=result[1])
            batch = box_predictions(processor, result, image, mapping)
            predictions.write(json.dumps(batch, separators=(",", ":"), allow_nan=False) + "\n")
            if segmentation:
                counts = compare_masks(processor, result, image, by_image[image["id"]], mapping, sorted(categories.values()))
                pixel_counts.write(json.dumps(counts, separators=(",", ":")) + "\n")
            if index == 1 or index % 100 == 0 or index == len(images):
                print(f"MUSA {physical}: {index}/{len(images)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    run(parser.parse_args())
