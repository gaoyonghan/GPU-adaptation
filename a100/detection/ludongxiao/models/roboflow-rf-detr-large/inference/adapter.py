"""Use the official RF-DETR Large weights and processor with COCO category IDs."""

import os
from types import SimpleNamespace

from PIL import Image
import torch

from coco_output import read_json, sha256, write_json

INPUT_SIZE = {"height": 704, "width": 704}
NUM_QUERIES = 300
CLASSIFIER_SIZE = 91
ATTENTION = "eager"
TRANSFORMERS_VERSION = "5.9.0"


def load(root, device, categories, stage):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import RfDetrForObjectDetection, RfDetrImageProcessor, __version__

    if __version__ != TRANSFORMERS_VERSION:
        raise RuntimeError(f"Expected transformers=={TRANSFORMERS_VERSION}, found {__version__}.")
    weights = root / "weights"
    source = read_json(weights / "source_manifest.json")
    for name, expected in source["sha256"].items():
        if sha256(weights / name) != expected:
            raise ValueError(f"Official RF-DETR file hash mismatch: {name}")

    processor = RfDetrImageProcessor.from_pretrained(weights, local_files_only=True)
    model, loading_info = RfDetrForObjectDetection.from_pretrained(
        weights,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation=ATTENTION,
        output_loading_info=True,
    )
    if any(loading_info.values()):
        raise ValueError(f"Checkpoint does not match the model architecture: {loading_info}")
    config = model.config
    if (
        config.num_labels != CLASSIFIER_SIZE or config.num_queries != NUM_QUERIES
        or config.backbone_config.image_size != INPUT_SIZE["height"]
        or not config.disable_custom_kernels or processor.size != INPUT_SIZE
    ):
        raise ValueError("Unexpected RF-DETR Large checkpoint or preprocessing configuration.")

    classes = {category["id"]: category["name"] for category in categories}
    valid_labels = {index: name for index, name in config.id2label.items() if name != "N/A"}
    if len(classes) != 80 or valid_labels != classes:
        raise ValueError("RF-DETR label IDs and names must match the 80 COCO categories.")

    model = model.eval().float().to(device)
    write_json(stage / "model_info.json", {
        "weight_revision": source["revision"],
        "weight_sha256": source["sha256"]["model.safetensors"],
        "transformers_version": __version__,
        "torch_version": torch.__version__,
        "device": str(next(model.parameters()).device),
        "dtype": "float32",
        "attention_implementation": config._attn_implementation,
        "disable_custom_kernels": config.disable_custom_kernels,
        "image_size": INPUT_SIZE,
        "queries": NUM_QUERIES,
        "class_count": len(classes),
        "confidence_threshold": 0.0,
        "postprocess": "Official RfDetrImageProcessor top 300 on CPU, omit unmapped logits, no NMS",
        "category_ids_identical_to_coco": True,
        "unused_classifier_ids": sorted(set(config.id2label) - classes.keys()),
    })

    def forward(tensor):
        return model(pixel_values=tensor, return_dict=True)

    def prepare(path):
        with Image.open(path) as image:
            inputs = processor(images=image.convert("RGB"), return_tensors="pt")
            return inputs.pixel_values, (image.height, image.width)

    def decode(raw, shape, image):
        if shape != (image["height"], image["width"]):
            raise ValueError(f"Unexpected image dimensions: {image['file_name']}")
        logits = raw.logits.detach().cpu()
        boxes = raw.pred_boxes.detach().cpu()
        if (
            logits.shape != (1, NUM_QUERIES, CLASSIFIER_SIZE) or boxes.shape != (1, NUM_QUERIES, 4)
            or not torch.isfinite(logits).all() or not torch.isfinite(boxes).all()
        ):
            raise ValueError(f"Unexpected RF-DETR Large output for {image['file_name']}")
        detections = processor.post_process_object_detection(
            SimpleNamespace(logits=logits, pred_boxes=boxes),
            threshold=0.0,
            target_sizes=[shape],
            top_k=NUM_QUERIES,
        )[0]
        return (
            (category_id, box, score)
            for category_id, box, score in zip(
                detections["labels"].tolist(), detections["boxes"].tolist(), detections["scores"].tolist(),
            )
            if category_id in classes
        )

    return forward, classes, prepare, decode
