"""Offline RT-DETR R101vd inference for the published roof checkpoint."""

import os
from types import SimpleNamespace

from PIL import Image
import torch

from coco_output import sha256, write_json

REVISION = '02460f22753964df59938b5dff5176790403658f'
FILE_HASHES = {
    "config.json": "568dba86201b79210a6ac5105b33af1e00311a8609831376a7303355e039a77f",
    "preprocessor_config.json": "cd38cd59999e7a95d68e487fbe5132df3d4e5c32a0836add57e6126ba0c4eaf1",
    "model.safetensors": "548f16553b1e5ba15d8a40ca89cfe43222b544669a8f5692d3d0a34a5d73f76f"
}


def load(root, device, _categories, stage):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import RTDetrForObjectDetection, RTDetrImageProcessor, __version__

    weights = root / "weights"
    for filename, expected in FILE_HASHES.items():
        if sha256(weights / filename) != expected:
            raise ValueError(f"Published RT-DETR file hash mismatch: {filename}")

    processor = RTDetrImageProcessor.from_pretrained(weights, local_files_only=True)
    model, loading_info = RTDetrForObjectDetection.from_pretrained(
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
        config.num_labels != 1 or config.id2label != {0: 'LABEL_0'} or config.num_queries != 300
        or not config.use_focal_loss or not config.disable_custom_kernels
        or processor.size != {"height": 640, "width": 640}
    ):
        raise ValueError("Unexpected RT-DETR checkpoint or processor settings.")

    # Category ID 0 is "building" in the author-linked validation annotation.
    classes = {0: "building"}
    model = model.eval().float().to(device)
    write_json(stage / "model_info.json", {
        "weight_revision": REVISION,
        "weight_sha256": FILE_HASHES["model.safetensors"],
        "transformers_version": __version__,
        "device": str(next(model.parameters()).device),
        "dtype": "float32",
        "attention_implementation": config._attn_implementation,
        "disable_custom_kernels": config.disable_custom_kernels,
        "image_size": processor.size,
        "queries": config.num_queries,
        "confidence_threshold": 0.0,
        "postprocess": "Transformers RTDetrImageProcessor, CPU, focal-loss top 300, no NMS",
        "category_mapping": {"checkpoint_name": "LABEL_0", "category_id": 0, "dataset_name": "building"},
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
            raise ValueError(f"Unexpected source image dimensions: {image['file_name']}")
        logits = raw.logits.detach().cpu()
        boxes = raw.pred_boxes.detach().cpu()
        if (logits.shape != (1, 300, 1) or boxes.shape != (1, 300, 4)
                or not torch.isfinite(logits).all() or not torch.isfinite(boxes).all()):
            raise ValueError(f"Unexpected RT-DETR output for {image['file_name']}")
        detections = processor.post_process_object_detection(
            SimpleNamespace(logits=logits, pred_boxes=boxes),
            threshold=0.0,
            target_sizes=[shape],
            use_focal_loss=True,
        )[0]
        return (
            (label, box, score)
            for label, box, score in zip(
                detections["labels"].tolist(), detections["boxes"].tolist(), detections["scores"].tolist(),
            )
        )

    return forward, classes, prepare, decode
