from pathlib import Path
from types import SimpleNamespace
import json,torch

class Processor:
    def __init__(self,transform,config):self.transform,self.config=transform,config
    def __call__(self,images,return_tensors='pt'):
        if return_tensors!='pt':raise ValueError('Only pt tensors are supported')
        return {'pixel_values':torch.stack([self.transform(img) for img in images])}
    def to_dict(self):return self.config

class ScriptWrapper(torch.nn.Module):
    def __init__(self,native,cfg):
        super().__init__();self.native=native
        self.config=SimpleNamespace(id2label={int(k):v for k,v in cfg['native_labels'].items()},num_labels=len(cfg['native_labels']),_attn_implementation=None)
    def forward(self,x):return self.native(x)

def load_native(weights,cfg):
    labels={int(k):v for k,v in cfg['native_labels'].items()}
    if cfg['output_mode']=='timm':
        import timm
        from safetensors.torch import load_file
        timm.layers.set_fused_attn(False)
        native=json.loads((weights/'config.json').read_text())
        if native['label_names']!=list(labels.values()) or native['num_classes']!=10000:raise ValueError('Expected exact native iNat2021 10K head')
        # Explicit strict loading avoids metadata num_classes=768 silently discarding the 10000-class trained head.
        model=timm.create_model(native['architecture'],pretrained=False,num_classes=10000,pretrained_cfg=native['pretrained_cfg'])
        state=load_file(str(weights/'model.safetensors'),device='cpu')
        assert list(state['head.weight'].shape)==[10000,1024] and list(state['head.bias'].shape)==[10000]
        result=model.load_state_dict(state,strict=True)
        if result.missing_keys or result.unexpected_keys:raise ValueError('Incomplete native timm loading')
        data=timm.data.resolve_model_data_config(model)
        assert list(data['input_size'])==[3,336,336]
        for key in ['crop_mode','crop_pct','interpolation','mean','std']:
            actual,expected=data[key],native['pretrained_cfg'][key]
            if key in ['mean','std']:actual,expected=tuple(actual),tuple(expected)
            if actual!=expected:
                raise ValueError('Native preprocessing changed: '+key)
        processor=Processor(timm.data.create_transform(**data,is_training=False),dict(library='timm',version=timm.__version__,data_config=data,fused_attention=False))
        model.config=SimpleNamespace(id2label=labels,num_labels=len(labels),_attn_implementation='eager')
        loading=dict(missing_keys=[],unexpected_keys=[],mismatched_keys=[],error_msgs=[],method='safetensors load_state_dict(strict=True); original 10000x1024 head',timm=timm.__version__)
    else:
        from torchvision import transforms
        native=torch.jit.load(str(weights/'SuSy.pt'),map_location='cpu')
        model=ScriptWrapper(native,cfg)
        class Crop:
            def __call__(self,image):
                w,h=image.size
                if min(w,h)<224:raise ValueError('SuSy requires an original 224x224 center patch; resizing/padding is not allowed')
                x,y=(w-224)//2,(h-224)//2
                return transforms.PILToTensor()(image.crop((x,y,x+224,y+224))).float()/255.
        processor=Processor(Crop(),dict(library='torchvision',method='original RGB center patch224, PILToTensor()/255, no resizing or normalization',reference='Author model card uses center-patch evaluation rather than patch voting'))
        loading=dict(missing_keys=[],unexpected_keys=[],mismatched_keys=[],error_msgs=[],method='Complete original serialized TorchScript graph; no replacement or reinitialization')
    return model,processor,loading
