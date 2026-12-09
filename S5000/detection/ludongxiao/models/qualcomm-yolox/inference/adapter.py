"""Original Qualcomm YOLOX-S FP32 export, native RGB preprocessing and COCO80."""
import math

from PIL import Image
import torch
from torch.nn import functional as F

from coco_output import read_json, sha256, write_json

CONFIDENCE = 0.001
NMS_IOU = 0.7


def load(root, device, categories, stage):
    import onnx
    import onnxruntime
    import torchvision
    from torchvision.transforms.functional import pil_to_tensor
    from torchvision.ops import batched_nms
    from graph_runtime import QualcommYOLOXONNX
    if not torchvision.extension._has_ops():
        raise RuntimeError('Native TorchVision CPU NMS is required')
    weights = root / 'weights'
    source = read_json(weights / 'source_manifest.json')
    for name, expected in source['sha256'].items():
        if sha256(weights / name) != expected:
            raise ValueError(f'Original Qualcomm asset SHA256 differs: {name}')
    asset = weights / 'yolox-onnx-float'
    metadata = read_json(asset / 'metadata.json')
    if metadata['precision'] != 'PRECISION_FLOAT' or metadata['model_id'] != 'yolox':
        raise ValueError('Expected the publisher original universal float YOLOX export')
    ordered = sorted(categories, key=lambda row: row['id'])
    names = (asset / 'labels.txt').read_text().splitlines()
    if len(ordered) != 80 or names != [row['name'] for row in ordered]:
        raise ValueError('Original asset labels must exactly match ordered COCO80')
    category_ids = [row['id'] for row in ordered]
    classes = {row['id']: row['name'] for row in ordered}
    model = QualcommYOLOXONNX(asset / 'yolox_onnx/yolox.onnx').eval().to(device)
    write_json(stage / 'model_info.json', dict(
        weight_revision=source['revision'], release=source['release'], variant=source['variant'],
        weight_sha256=source['sha256']['yolox-onnx-float/yolox_onnx/yolox.onnx'],
        external_data_sha256=source['sha256']['yolox-onnx-float/yolox_onnx/yolox.data'],
        source_archive_sha256=source['archive_sha256'], source_artifact=source['source_artifact'],
        execution_backend='Original Qualcomm ONNX nodes and external initializer tensors executed with PyTorch/MUSA; not Qualcomm QNN or ONNX Runtime MUSA EP',
        onnx_version=onnx.__version__, onnxruntime_cpu_reference_version=onnxruntime.__version__,
        torchvision_version=torchvision.__version__, device=str(next(model.buffers()).device), dtype='float32',
        graph_summary=model.graph_summary, image_size=[640,640], input_color='RGB', input_range=[0,1],
        preprocessing='QAI0.67.0 CocoDataset: PILToTensor float /255, CPU torch bilinear resize align_corners=False antialias=False, floor dimensions, centered zero padding',
        nms_confidence=CONFIDENCE, nms_iou=NMS_IOU, nms_device='cpu', nms_class_aware=True,
        nms_max_detections=None, confidence_policy='Task unified AP threshold0.001; official QAI evaluator default0.25 and app default0.45 are not used',
        native_output_score='Objectness sigmoid multiplied by maximum class sigmoid, computed in original graph',
        coordinate_restore='Subtract centered integer left/top padding, divide original aspect-ratio scale; native asymmetric boundary clamp',
        category_mapping=[dict(label_index=i, checkpoint_name=row['name'], category_id=row['id'], coco_name=row['name'])
                          for i,row in enumerate(ordered)],
    ))

    def prepare(path):
        with Image.open(path) as image:
            width,height = image.size
            tensor = pil_to_tensor(image.convert('RGB')).unsqueeze(0).float() / 255.0
        scale = min(640/height, 640/width)
        new_height,new_width = math.floor(height*scale),math.floor(width*scale)
        tensor = F.interpolate(tensor, size=(new_height,new_width), mode='bilinear', align_corners=False, antialias=False)
        left,top = (640-new_width)//2, (640-new_height)//2
        tensor = F.pad(tensor, (left,640-new_width-left,top,640-new_height-top), mode='constant', value=0)
        if tensor.shape != (1,3,640,640) or tensor.dtype != torch.float32:
            raise ValueError('Unexpected native QAI input tensor')
        return tensor, (height,width,scale,left,top)

    def decode(raw, transform, image):
        height,width,scale,left,top = transform
        if (height,width) != (image['height'],image['width']):
            raise ValueError('Decoded image dimensions differ from official COCO metadata')
        boxes,scores,labels = (raw[name].detach().cpu() for name in ['boxes','scores','class_idx'])
        if (boxes.shape != (1,8400,4) or scores.shape != (1,8400) or labels.shape != (1,8400)
                or labels.dtype != torch.uint8 or not torch.isfinite(boxes).all()
                or not torch.isfinite(scores).all() or not ((scores>=0)&(scores<=1)).all()
                or not (labels<80).all()):
            raise ValueError('Unexpected original YOLOX output values/interface')
        selected = torch.nonzero(scores[0] >= CONFIDENCE).squeeze(-1)
        boxes,scores,labels = boxes[0,selected],scores[0,selected],labels[0,selected]
        if len(scores):
            keep = batched_nms(boxes,scores,labels,NMS_IOU)
            boxes,scores,labels = boxes[keep],scores[keep],labels[keep]
            boxes = boxes.clone().float()
            boxes[:,[0,2]] = (boxes[:,[0,2]]-left)/scale
            boxes[:,[1,3]] = (boxes[:,[1,3]]-top)/scale
            # Preserve QAI transform_boxes_to_original_size exactly.
            boxes[:,0].clamp_(min=0); boxes[:,1].clamp_(min=0)
            boxes[:,2].clamp_(max=width); boxes[:,3].clamp_(max=height)
        return ((category_ids[label],box,score) for label,box,score in
                zip(labels.tolist(),boxes.tolist(),scores.tolist()))

    return model,classes,prepare,decode
