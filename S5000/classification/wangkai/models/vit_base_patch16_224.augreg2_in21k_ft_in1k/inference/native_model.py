from pathlib import Path
from types import SimpleNamespace
import json,torch,timm
from safetensors.torch import load_file
from timm.data import resolve_model_data_config,create_transform,ImageNetInfo
from timm.layers import set_fused_attn

class NativeClassifier(torch.nn.Module):
    def __init__(self,weights,dtype=torch.float32):
        super().__init__()
        from download_weights import FILES,matches
        weights=Path(weights)
        for n,(size,h) in FILES.items():
            if not matches(weights/n,size,h):raise ValueError(f'Checkpoint integrity failure: {n}')
        config=json.loads((weights/'config.json').read_text())
        if config['architecture']!='vit_base_patch16_224' or config['pretrained_cfg']['tag']!='augreg2_in21k_ft_in1k' or config['num_classes']!=1000:raise ValueError('Incorrect ViT AugReg2 variant')
        # Explicit eager attention uses ordinary PyTorch ops on MUSA.
        set_fused_attn(False)
        self.native=timm.create_model(config['architecture'],pretrained=False,pretrained_cfg=config['pretrained_cfg'],num_classes=config['num_classes'],global_pool=config['global_pool'],**config.get('model_args',{}))
        self.native.load_state_dict(load_file(str(weights/'model.safetensors'),device='cpu'),strict=True)
        self.native.eval().to(dtype=dtype)
        if self.native.head.out_features!=1000:raise ValueError('Incorrect classifier head')
        self.data_config=resolve_model_data_config(self.native)
        if tuple(self.data_config['input_size'])!=(3,224,224) or self.data_config['crop_pct']!=0.9 or self.data_config['interpolation']!='bicubic':raise ValueError('Incorrect native preprocessing')
        if tuple(self.data_config['mean']) != (0.5,0.5,0.5) or tuple(self.data_config['std']) != (0.5,0.5,0.5):raise ValueError('Incorrect normalization')
        info=ImageNetInfo('imagenet-1k');self.synsets=info.label_names()
        self.config=SimpleNamespace(num_labels=1000,id2label=dict(enumerate(info.label_descriptions())))
    def forward(self,pixel_values):return SimpleNamespace(logits=self.native(pixel_values))

class Processor:
    def __init__(self,data_config):self.transform=create_transform(**data_config,is_training=False)
    def __call__(self,images,return_tensors='pt'):return {'pixel_values':self.transform(images.convert('RGB')).unsqueeze(0)}
