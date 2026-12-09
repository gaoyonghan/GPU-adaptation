"""Offline Transformers RT-DETRv2 inference and COCO category conversion."""

import os
from types import SimpleNamespace

from PIL import Image
import torch

from coco_output import read_json, sha256, write_json

TRANSFORMERS_VERSION = "4.51.3"
CLASS_ALIASES = {
    "motorbike": "motorcycle",
    "aeroplane": "airplane",
    "sofa": "couch",
    "pottedplant": "potted plant",
    "diningtable": "dining table",
    "tvmonitor": "tv",
}


def load(root, device, categories, stage):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import RTDetrV2ForObjectDetection, RTDetrImageProcessor, __version__

    if __version__ != TRANSFORMERS_VERSION:
        raise RuntimeError(f"Expected transformers=={TRANSFORMERS_VERSION}, found {__version__}.")
    weights = root / "weights"
    source = read_json(weights / "source_manifest.json")
    for filename, expected in source["sha256"].items():
        if sha256(weights / filename) != expected:
            raise ValueError(f"Published RT-DETRv2 file hash mismatch: {filename}")

    processor = RTDetrImageProcessor.from_pretrained(weights, local_files_only=True)
    model, loading_info = RTDetrV2ForObjectDetection.from_pretrained(
        weights,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if any(loading_info.values()):
        raise ValueError(f"Checkpoint does not match the model architecture: {loading_info}")
    config = model.config
    if (
        config.num_labels != 80 or config.num_queries != 300
        or not config.use_focal_loss or not config.disable_custom_kernels
        or config.backbone_config.depths != [3, 4, 23, 3]
        or config.decoder_method != "default" or config.decoder_layers != 6
        or processor.do_normalize or processor.do_pad or not processor.do_rescale
        or processor.size != {"height": 640, "width": 640}
    ):
        raise ValueError("Unexpected RT-DETRv2 checkpoint or processor settings.")

    ordered = sorted(categories, key=lambda category: category["id"])
    canonical_names = [category["name"] for category in ordered]
    model_names = [config.id2label[index] for index in range(config.num_labels)]
    if [CLASS_ALIASES.get(name, name) for name in model_names] != canonical_names:
        raise ValueError("Checkpoint labels do not match COCO category order.")
    category_ids = [category["id"] for category in ordered]
    classes = dict(zip(category_ids, canonical_names))
    model = model.eval().float().to(device)
    write_json(stage / "model_info.json", {
        "weight_revision": source["revision"],
        "weight_sha256": source["sha256"]["model.safetensors"],
        "transformers_version": __version__,
        "device": str(next(model.parameters()).device),
        "dtype": "float32",
        "attention_implementation": config._attn_implementation,
        "disable_custom_kernels": config.disable_custom_kernels,
        "image_size": processor.size,
        "backbone_depths": config.backbone_config.depths,
        "decoder_layers": config.decoder_layers,
        "decoder_method": config.decoder_method,
        "queries": config.num_queries,
        "confidence_threshold": 0.0,
        "postprocess": "Transformers RTDetrImageProcessor, CPU, focal-loss top 300, no NMS",
        "category_mapping": [
            {"label_index": index, "checkpoint_name": name, "category_id": category_id, "coco_name": classes[category_id]}
            for index, (name, category_id) in enumerate(zip(model_names, category_ids))
        ],
    })

    def forward(tensor):
        return model(pixel_values=tensor, return_dict=True)

    def prepare(path):
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            tensor = processor(images=rgb, return_tensors="pt").pixel_values
            return tensor, (image.height, image.width)

    def decode(raw, shape, image):
        if shape != (image["height"], image["width"]):
            raise ValueError(f"Unexpected image dimensions: {image['file_name']}")
        logits = raw.logits.detach().cpu()
        boxes = raw.pred_boxes.detach().cpu()
        if (logits.shape != (1, 300, 80) or boxes.shape != (1, 300, 4)
                or not torch.isfinite(logits).all() or not torch.isfinite(boxes).all()):
            raise ValueError(f"Unexpected RT-DETRv2 output for {image['file_name']}")
        detections = processor.post_process_object_detection(
            SimpleNamespace(logits=logits, pred_boxes=boxes),
            threshold=0.0,
            target_sizes=[shape],
            use_focal_loss=True,
        )[0]
        return (
            (category_ids[label], box, score)
            for label, box, score in zip(
                detections["labels"].tolist(), detections["boxes"].tolist(), detections["scores"].tolist(),
            )
        )

    return forward, classes, prepare, decode
