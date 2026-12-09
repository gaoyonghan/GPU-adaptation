"""Load the original D-FINE xlarge COCO checkpoint and preserve all 80 categories."""

import os
from types import SimpleNamespace

from PIL import Image
import torch

from coco_output import read_json, sha256, write_json

TRANSFORMERS_VERSION = '5.9.0'
ALIASES = {'motorbike': 'motorcycle', 'aeroplane': 'airplane', 'sofa': 'couch',
           'pottedplant': 'potted plant', 'diningtable': 'dining table', 'tvmonitor': 'tv'}


def load(root, device, categories, stage):
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    from transformers import DFineForObjectDetection, RTDetrImageProcessor, __version__
    if __version__ != TRANSFORMERS_VERSION:
        raise RuntimeError(f'Expected transformers {TRANSFORMERS_VERSION}, found {__version__}')
    weights = root / 'weights'
    source = read_json(weights / 'source_manifest.json')
    for name, expected in source['sha256'].items():
        if sha256(weights / name) != expected:
            raise ValueError(f'Published D-FINE file SHA256 mismatch: {name}')
    processor = RTDetrImageProcessor.from_pretrained(weights, local_files_only=True)
    model, loading_info = DFineForObjectDetection.from_pretrained(
        weights, local_files_only=True, use_safetensors=True,
        attn_implementation='eager', output_loading_info=True,
    )
    if any(loading_info.values()):
        raise ValueError(f'D-FINE checkpoint did not load cleanly: {loading_info}')
    config = model.config
    if (config.num_labels != 80 or config.num_queries != 300 or config.decoder_layers != 6
            or config.decoder_method != 'default' or not config.use_focal_loss
            or config.backbone_config.model_type != 'hgnet_v2'
            or config.backbone_config.depths != [3, 4, 6, 3]
            or config.backbone_config.stage_num_blocks != [1, 2, 5, 2]
            or config.backbone_config.stage_out_channels != [128, 512, 1024, 2048]
            or config.encoder_hidden_dim != 384
            or config.encoder_in_channels != [512, 1024, 2048]
            or config.decoder_in_channels != [384, 384, 384]
            or config.d_model != 256
            or processor.size != {'height': 640, 'width': 640}
            or processor.do_normalize or processor.do_pad or not processor.do_rescale
            or not processor.do_resize):
        raise ValueError('Unexpected D-FINE xlarge model or processor configuration')
    ordered = sorted(categories, key=lambda row: row['id'])
    names = [row['name'] for row in ordered]
    model_names = [config.id2label[index] for index in range(80)]
    if len(ordered) != 80 or [ALIASES.get(name, name) for name in model_names] != names:
        raise ValueError('D-FINE labels do not match the ordered COCO80 categories')
    category_ids = [row['id'] for row in ordered]
    classes = dict(zip(category_ids, names))
    model = model.eval().float().to(device)
    write_json(stage / 'model_info.json', dict(
        weight_revision=source['revision'], weight_sha256=source['sha256']['model.safetensors'],
        transformers_version=__version__, device=str(next(model.parameters()).device), dtype='float32',
        attention_implementation=config._attn_implementation,
        deformable_attention='Native Transformers PyTorch grid_sample, bilinear, zeros, align_corners=False',
        backbone=config.backbone_config.model_type, backbone_depths=config.backbone_config.depths,
        backbone_stage_num_blocks=config.backbone_config.stage_num_blocks,
        backbone_stage_out_channels=config.backbone_config.stage_out_channels,
        encoder_hidden_dim=config.encoder_hidden_dim, encoder_in_channels=config.encoder_in_channels,
        decoder_in_channels=config.decoder_in_channels, d_model=config.d_model,
        parameters=sum(parameter.numel() for parameter in model.parameters()),
        decoder_layers=config.decoder_layers, decoder_method=config.decoder_method,
        image_processor=type(processor).__name__, image_processor_backend='torchvision, CPU',
        image_size={'height': processor.size.height, 'width': processor.size.width}, do_normalize=processor.do_normalize,
        do_pad=processor.do_pad, rescale_factor=processor.rescale_factor,
        queries=300, confidence_threshold=0.0,
        postprocess='Original RTDetrImageProcessor on CPU; sigmoid query-class global top300; no NMS',
        category_mapping=[dict(label_index=i, checkpoint_name=name, category_id=cat, coco_name=classes[cat])
                          for i, (name, cat) in enumerate(zip(model_names, category_ids))],
    ))

    def prepare(path):
        with Image.open(path) as image:
            tensor = processor(images=image.convert('RGB'), return_tensors='pt', device='cpu').pixel_values
            if tensor.shape != (1, 3, 640, 640) or tensor.dtype != torch.float32:
                raise ValueError('Unexpected preprocessed D-FINE input')
            return tensor, (image.height, image.width)

    def decode(raw, shape, image):
        if shape != (image['height'], image['width']):
            raise ValueError(f"Unexpected image dimensions: {image['file_name']}")
        logits, boxes = raw.logits.detach().cpu(), raw.pred_boxes.detach().cpu()
        if (logits.shape != (1, 300, 80) or boxes.shape != (1, 300, 4)
                or not torch.isfinite(logits).all() or not torch.isfinite(boxes).all()):
            raise ValueError('Unexpected D-FINE detection output')
        detections = processor.post_process_object_detection(
            SimpleNamespace(logits=logits, pred_boxes=boxes), threshold=0.0,
            target_sizes=[shape], use_focal_loss=True,
        )[0]
        return ((category_ids[label], box, score)
                for label, box, score in zip(detections['labels'].tolist(),
                                            detections['boxes'].tolist(), detections['scores'].tolist()))

    return model, classes, prepare, decode
