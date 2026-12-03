"""Original DETR ResNet101-DC5 weights, native processor, sparse COCO80 IDs."""
import os
from types import SimpleNamespace

from PIL import Image
import torch

from coco_output import read_json, sha256, write_json


def load(root, device, categories, stage):
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    from transformers import DetrConfig, DetrForObjectDetection, DetrImageProcessor, __version__
    from transformers.models.detr.modeling_detr import DetrFrozenBatchNorm2d
    import timm
    if __version__ != '4.51.3' or timm.__version__ != '1.0.15':
        raise RuntimeError(f'Unexpected runtime: transformers={__version__}, timm={timm.__version__}')
    weights = root / 'weights'
    source = read_json(weights / 'source_manifest.json')
    for name, expected in source['sha256'].items():
        if sha256(weights / name) != expected:
            raise ValueError(f'Published file SHA256 mismatch: {name}')
    config = DetrConfig.from_pretrained(weights, local_files_only=True, use_pretrained_backbone=False)
    processor = DetrImageProcessor.from_pretrained(weights, local_files_only=True)
    model, loading_info = DetrForObjectDetection.from_pretrained(
        weights, config=config, local_files_only=True, use_safetensors=False,
        attn_implementation='eager', output_loading_info=True,
    )
    allowed_counters = {f'{name}.num_batches_tracked' for name, module in model.named_modules()
                        if isinstance(module, DetrFrozenBatchNorm2d)}
    unexpected = set(loading_info.get('unexpected_keys', []))
    if (unexpected - allowed_counters or loading_info.get('missing_keys')
            or loading_info.get('mismatched_keys') or loading_info.get('error_msgs')):
        raise ValueError(f'Checkpoint did not load cleanly: {loading_info}')
    classes = {row['id']: row['name'] for row in categories}
    valid_labels = {int(index): name for index, name in config.id2label.items() if name != 'N/A'}
    if len(classes) != 80 or valid_labels != classes:
        raise ValueError('Checkpoint sparse labels do not match the complete official COCO80 dictionary')
    if (config.backbone != 'resnet101' or not config.dilation or config.num_queries != 100
            or config.num_labels != 91 or config.encoder_layers != 6 or config.decoder_layers != 6
            or config.d_model != 256 or not config.use_timm_backbone or config.use_pretrained_backbone
            or processor.size != {'shortest_edge': 800, 'longest_edge': 1333}
            or processor.image_mean != [0.485, 0.456, 0.406]
            or processor.image_std != [0.229, 0.224, 0.225]
            or not processor.do_normalize or not processor.do_resize or not processor.do_rescale):
        raise ValueError('Unexpected model or processor configuration')
    model = model.eval().float().to(device)
    write_json(stage / 'model_info.json', dict(
        weight_revision=source['revision'], weight_sha256=source['sha256']['pytorch_model.bin'],
        transformers_version=__version__, timm_version=timm.__version__,
        device=str(next(model.parameters()).device), dtype='float32',
        backbone=config.backbone, dilation=config.dilation, backbone_output_stride=16,
        encoder_layers=config.encoder_layers, decoder_layers=config.decoder_layers,
        attention_implementation=config._attn_implementation,
        image_processor=type(processor).__name__, image_processor_backend='PIL/NumPy, CPU',
        image_size=dict(processor.size), image_mean=processor.image_mean, image_std=processor.image_std,
        do_pad=False, rescale_factor=processor.rescale_factor, queries=config.num_queries,
        label_slots=config.num_labels, classifier_outputs=model.class_labels_classifier.out_features,
        confidence_threshold=0.0, loading_info=loading_info,
        discarded_frozen_batchnorm_counters=sorted(unexpected),
        postprocess='Native DetrImageProcessor on CPU: softmax, discard final no-object, best class per query, threshold=0, filter N/A labels; no NMS',
        category_mapping=[dict(label_index=key, checkpoint_name=name, category_id=key, coco_name=name)
                          for key, name in sorted(classes.items())],
        parameters=sum(parameter.numel() for parameter in model.parameters()),
    ))

    def prepare(path):
        with Image.open(path) as image:
            shape = (image.height, image.width)
            tensor = processor(images=image.convert('RGB'), return_tensors='pt', do_pad=False).pixel_values
        if (tensor.ndim != 4 or tensor.shape[:2] != (1, 3) or tensor.dtype != torch.float32
                or max(tensor.shape[2:]) > 1333 or min(tensor.shape[2:]) > 800):
            raise ValueError('Unexpected preprocessed DETR input')
        return tensor, shape

    def decode(raw, shape, image):
        if shape != (image['height'], image['width']):
            raise ValueError(f"Unexpected dimensions: {image['file_name']}")
        logits, boxes = raw.logits.detach().cpu(), raw.pred_boxes.detach().cpu()
        if (logits.shape != (1, 100, 92) or boxes.shape != (1, 100, 4)
                or not torch.isfinite(logits).all() or not torch.isfinite(boxes).all()):
            raise ValueError('Unexpected DETR prediction tensors')
        detections = processor.post_process_object_detection(
            SimpleNamespace(logits=logits, pred_boxes=boxes), threshold=0.0,
            target_sizes=torch.tensor([shape], dtype=torch.int64),
        )[0]
        for label, corners, score in zip(detections['labels'], detections['boxes'], detections['scores']):
            category = int(label)
            if category in classes:
                yield category, corners.tolist(), float(score)

    return model, classes, prepare, decode
