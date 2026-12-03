"""Load the public checkpoint and decode its original COCO category IDs."""

import os
from types import SimpleNamespace

from PIL import Image
import torch

from coco_output import read_json, sha256, write_json

TRANSFORMERS_VERSION = "4.51.3"
TIMM_VERSION = "1.0.15"
IMAGE_SIZE = {"shortest_edge": 800, "longest_edge": 1333}
QUERIES = 300
CLASSIFIER_SIZE = 91
TOP_K = 100
FROZEN_BN_COUNTERS = {
    f"model.backbone.conv_encoder.model.layer{layer}.0.downsample.1.num_batches_tracked"
    for layer in range(1, 5)
}


def load(root, device, categories, stage):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import timm
    from transformers import (
        ConditionalDetrConfig, ConditionalDetrForObjectDetection,
        ConditionalDetrImageProcessor, __version__,
    )

    if __version__ != TRANSFORMERS_VERSION or timm.__version__ != TIMM_VERSION:
        raise RuntimeError(f"Expected transformers=={TRANSFORMERS_VERSION} and timm=={TIMM_VERSION}.")
    weights = root / "weights"
    source = read_json(weights / "source_manifest.json")
    for name, expected in source["sha256"].items():
        if sha256(weights / name) != expected:
            raise ValueError(f"Official Conditional DETR file SHA-256 mismatch: {name}")

    processor = ConditionalDetrImageProcessor.from_pretrained(weights, local_files_only=True)
    config = ConditionalDetrConfig.from_pretrained(
        weights, local_files_only=True, use_pretrained_backbone=False,
    )
    if (
        config.backbone != "resnet50" or not config.use_timm_backbone
        or config.num_queries != QUERIES or config.num_labels != CLASSIFIER_SIZE
        or processor.size != IMAGE_SIZE or not processor.do_normalize
    ):
        raise ValueError("Unexpected Conditional DETR model or image processor configuration.")
    classes = {category["id"]: category["name"] for category in categories}
    valid_labels = {index: name for index, name in config.id2label.items() if name != "N/A"}
    if len(classes) != 80 or valid_labels != classes:
        raise ValueError("Publisher label IDs and names must match the 80 COCO categories.")

    model, loading_info = ConditionalDetrForObjectDetection.from_pretrained(
        weights, config=config, local_files_only=True, use_safetensors=True,
        attn_implementation="eager", output_loading_info=True,
    )
    # Frozen batch normalization uses saved moments and has no training counters.
    unused = set(loading_info.pop("unexpected_keys"))
    if unused - FROZEN_BN_COUNTERS or any(loading_info.values()):
        raise ValueError(f"Conditional DETR checkpoint did not load cleanly: {loading_info}, extra keys: {sorted(unused)}")
    model = model.eval().float().to(device)
    write_json(stage / "model_info.json", {
        "weight_revision": source["revision"],
        "weight_sha256": source["sha256"]["model.safetensors"],
        "transformers_version": __version__,
        "timm_version": timm.__version__,
        "device": str(next(model.parameters()).device),
        "dtype": "float32",
        "attention_implementation": config._attn_implementation,
        "backbone": config.backbone,
        "unused_frozen_bn_counters": sorted(unused),
        "image_size": processor.size,
        "queries": QUERIES,
        "class_count": len(classes),
        "confidence_threshold": 0.0,
        "top_k": TOP_K,
        "postprocess": "Conditional DETR sigmoid top 100 on CPU, omit non-COCO IDs",
        "unused_classifier_ids": sorted(set(config.id2label) - classes.keys()),
    })

    def forward(tensor):
        # A single resized image has no padding, so the model creates an all-ones pixel mask.
        return model(pixel_values=tensor, return_dict=True)

    def prepare(path):
        with Image.open(path) as image:
            values = processor(images=image.convert("RGB"), return_tensors="pt", do_pad=False).pixel_values
            return values, (image.height, image.width)

    def decode(raw, shape, image):
        if shape != (image["height"], image["width"]):
            raise ValueError(f"Unexpected image dimensions: {image['file_name']}")
        logits, boxes = raw.logits.detach().cpu(), raw.pred_boxes.detach().cpu()
        if (
            logits.shape != (1, QUERIES, CLASSIFIER_SIZE) or boxes.shape != (1, QUERIES, 4)
            or not torch.isfinite(logits).all() or not torch.isfinite(boxes).all()
        ):
            raise ValueError(f"Unexpected Conditional DETR outputs for {image['file_name']}")
        detections = processor.post_process_object_detection(
            SimpleNamespace(logits=logits, pred_boxes=boxes),
            threshold=0.0, target_sizes=[shape], top_k=TOP_K,
        )[0]
        return (
            (category_id, box, score)
            for category_id, box, score in zip(
                detections["labels"].tolist(), detections["boxes"].tolist(), detections["scores"].tolist(),
            )
            if category_id in classes
        )

    return forward, classes, prepare, decode
