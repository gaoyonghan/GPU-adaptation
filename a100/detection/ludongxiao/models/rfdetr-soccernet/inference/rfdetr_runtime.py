"""Strict original-weight inference using the unmodified RF-DETR 1.2.1 network."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import types

ROOT = Path(__file__).resolve().parent
CLASSES = ['ball', 'player', 'referee', 'goalkeeper']
_TV_SCHEMA = None


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def network_imports():
    import torch
    global _TV_SCHEMA
    # The torchvision binary wheel targets CUDA and cannot load its extension
    # against MUSA PyTorch. RF-DETR uses its original Python transforms only.
    # Declare the unused NMS schema for torchvision's fake registration. There
    # is deliberately no NMS kernel; invoking that operator still raises.
    try:
        torch._C._dispatch_has_kernel_for_dispatch_key('torchvision::nms', 'Meta')
    except RuntimeError:
        _TV_SCHEMA = torch.library.Library('torchvision', 'FRAGMENT')
        _TV_SCHEMA.define('nms(Tensor dets, Tensor scores, float iou_threshold) -> Tensor')
    # Bypass only the package's training/API __init__, keeping all network
    # modules byte-identical to the published 1.2.1 wheel.
    if 'rfdetr' not in sys.modules:
        package = types.ModuleType('rfdetr')
        package.__path__ = [str(ROOT / 'vendor/rfdetr')]
        package.__spec__ = importlib.util.spec_from_loader('rfdetr', loader=None, is_package=True)
        sys.modules['rfdetr'] = package
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    from rfdetr.models.lwdetr import build_model, PostProcess
    return build_model, PostProcess


def build_network(config):
    build_model, _ = network_imports()
    args = argparse.Namespace(**config)
    args.device = 'cpu'
    args.pretrain_weights = 'original-complete-checkpoint'
    args.gradient_checkpointing = False
    args.amp = False
    model = build_model(args)
    model.reinitialize_detection_head(4)
    return model.float().eval()


def configure_device(name):
    import torch
    if name.startswith('musa'):
        import torch_musa
        if not torch.musa.is_available():
            raise RuntimeError('MUSA device unavailable; CPU fallback is disabled.')
        torch.backends.mudnn.allow_tf32 = False
        torch.backends.musa.matmul.allow_tf32 = False
    elif name.startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    elif name != 'cpu':
        raise ValueError('Expected musa:0, cuda:0, or cpu')
    device = torch.device(name)
    if device.type == 'musa' and device.index is None:
        device = torch.device('musa', torch.musa.current_device())
    elif device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    return device


def sync(device):
    import torch
    if device.type == 'musa':
        torch.musa.synchronize(device)
    elif device.type == 'cuda':
        torch.cuda.synchronize(device)


def load_model(device, weights_dir=None):
    weights_dir = ROOT / 'model' if weights_dir is None else weights_dir
    from safetensors.torch import load_file
    provenance = json.loads((weights_dir / 'provenance.json').read_text())
    weights = weights_dir / 'model.safetensors'
    if sha256(weights) != provenance['delivery_checkpoint_sha256']:
        raise ValueError('Checkpoint SHA256 mismatch')
    config = json.loads((weights_dir / 'network_config.json').read_text())
    model = build_network(config)
    model.load_state_dict(load_file(str(weights)), strict=True)
    return model.to(device), config, provenance


def preprocess(image, size):
    import torchvision.transforms.functional as F
    tensor = F.to_tensor(image.convert('RGB'))
    tensor = F.normalize(tensor, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    return F.resize(tensor, [size, size]).unsqueeze(0)


def postprocess(output, height, width, threshold):
    import torch
    _, PostProcess = network_imports()
    # Original RF-DETR top-300 sigmoid query/class ranking, without NMS.
    sizes = torch.tensor([[height, width]], device=output['pred_logits'].device)
    result = PostProcess(num_select=300)(output, sizes)[0]
    keep = result['scores'] > threshold
    return {key: value[keep].detach().cpu() for key, value in result.items()}
