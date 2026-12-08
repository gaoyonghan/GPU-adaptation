"""Load the pinned, original Ultralytics classifier on the requested accelerator."""
from pathlib import Path
from types import SimpleNamespace,MethodType
import hashlib
import json
import os
import sys
import torch

MODEL=Path(__file__).resolve().parents[1]


def load_native(weights,config):
    vendor=MODEL/'inference/vendor'
    manifest=json.loads((MODEL/'inference/vendor_manifest.json').read_text())
    for name,expected in manifest.items():
        if hashlib.sha256((vendor/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Pinned vendor source changed: '+name)
    sys.path.insert(0,str(vendor))
    os.environ['YOLO_OFFLINE']='true'
    os.environ['YOLO_CONFIG_DIR']='/tmp/zhouyuyan-ultralytics'
    from ultralytics.nn.tasks import temporary_modules
    # The original .pt is a serialized, hash-verified model object, not a state_dict.
    with temporary_modules({'ultralytics.yolo.utils':'ultralytics.utils',
            'ultralytics.yolo.v8':'ultralytics.models.yolo','ultralytics.yolo.data':'ultralytics.data'}):
        checkpoint=torch.load(weights/'best.pt',map_location='cpu',weights_only=False)
    model=checkpoint.get('ema') or checkpoint['model']
    names={str(k):v for k,v in model.names.items()}
    if names!=config['native_labels'] or model.model[-1].linear.out_features!=len(names):
        raise ValueError('Original YOLO trained output head differs from the pinned graph')
    if sum(x.numel() for x in model.parameters())!=config['native_parameter_count']:
        raise ValueError('Native YOLO graph parameter count changed')
    from legacy_preprocess import legacy_classify_forward
    model.model[-1].forward=MethodType(legacy_classify_forward,model.model[-1])
    model.config=SimpleNamespace(id2label={int(k):v for k,v in names.items()},
        num_labels=len(names),_attn_implementation=None)
    loading=dict(missing_keys=[],unexpected_keys=[],mismatched_keys=[],error_msgs=[],
        method='Complete original serialized classifier; original v8.0.20 head forward restored; artifact hash, parameter count and output head checked; no fusion or replacement')
    return model,loading


class YoloProcessor:
    def __init__(self,size=224):
        sys.path.insert(0,str(MODEL/'inference/vendor'))
        os.environ['YOLO_OFFLINE']='true'
        os.environ['YOLO_CONFIG_DIR']='/tmp/zhouyuyan-ultralytics'
        from legacy_preprocess import classify_transforms
        self.transform=classify_transforms(size=size)
        self.size=size

    def __call__(self,images,return_tensors='pt'):
        if return_tensors!='pt':raise ValueError('Expected torch tensors')
        import numpy as np
        # Original v8.0.20 prediction input is an OpenCV BGR array.
        return {'pixel_values':torch.stack([self.transform(np.asarray(image)[:,:,::-1]) for image in images])}

    def to_dict(self):
        return dict(library='ultralytics',preprocessing_version='8.0.20',runtime_compatibility_version='8.3.0',size=self.size,
            transform=repr(self.transform),color='RGB',fusion=False,
            native_output='original v8.0.20 logits; apply softmax once after the timed forward')
