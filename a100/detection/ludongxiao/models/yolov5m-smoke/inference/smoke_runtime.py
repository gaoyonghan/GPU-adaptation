"""Load only this verified YOLOv5 model; all inference class definitions remain 7.0.6."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT/'vendor'
sys.path.insert(0, str(VENDOR))


def state_hash(model):
    value = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        tensor = tensor.detach().cpu().contiguous()
        value.update(name.encode()+b'\0'+str(tensor.dtype).encode()+b'\0'+str(tuple(tensor.shape)).encode()+b'\0')
        value.update(tensor.numpy().tobytes())
    return value.hexdigest()


def load_model(weights, device, provenance=None):
    import torch
    manifest = json.loads((provenance or ROOT/'model/provenance.json').read_text())
    weights = Path(weights)
    if hashlib.sha256(weights.read_bytes()).hexdigest() != manifest['delivery_checkpoint_sha256']:
        raise ValueError('Checkpoint differs from the verified sanitized model.')
    # This model-only pickle is created from the pinned author checkpoint.
    checkpoint = torch.load(weights, map_location='cpu', weights_only=False)
    if set(checkpoint) != {'model', 'provenance'}:
        raise ValueError('Unexpected checkpoint metadata.')
    model = checkpoint['model'].float().eval()
    if state_hash(model) != manifest['float32_state_dict_sha256']:
        raise ValueError('Model tensor digest does not match author-weight audit.')
    # Keep checkpoint convolution/BatchNorm structure unchanged on both devices.
    # No fuse, AMP, augmentation, AutoShape, or torchvision operation is applied.
    return model.to(device)
