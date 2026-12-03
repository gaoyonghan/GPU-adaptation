"""Original Armaggheddon YOLO11n checkpoint with its Ultralytics 8.3.202 classes."""
from pathlib import Path
import hashlib
import importlib
import json
import os

ROOT=Path(__file__).resolve().parent
MODEL_SHA256='3629fc7abe8cca55ff490e16cccad7a100cbd814881163258815513e0a37881f'
ULTRALYTICS_VERSION='8.3.202'
SIDE = 1280
MODEL_FILE = 'yolo11n_doc_layout.pt'
CLASSES = ('Caption', 'Footnote', 'Formula', 'List-item', 'Page-footer', 'Page-header',
           'Picture', 'Section-header', 'Table', 'Text', 'Title')
OUTPUT_SHAPE = (1, 4 + len(CLASSES), 33600)

def configure():
    config=ROOT.parent/'result/.cache/ultralytics_83202';config.mkdir(parents=True,exist_ok=True)
    os.environ['YOLO_CONFIG_DIR']=str(config)
    os.environ['YOLO_AUTOINSTALL']='false';os.environ['YOLO_OFFLINE']='true'
    settings={'settings_version':'0.0.6','datasets_dir':str(ROOT/'data'),'weights_dir':str(ROOT/'model'),
              'runs_dir':str(ROOT/'results'),'uuid':hashlib.sha256(str(ROOT).encode()).hexdigest(),
              'sync':False,'api_key':'','openai_api_key':'',
              **{name:False for name in ['clearml','comet','dvc','hub','mlflow','neptune','raytune','tensorboard','wandb','vscode_msg','openvino_msg']}}
    (config/'settings.json').write_text(json.dumps(settings,indent=2)+'\n')

configure()
import cv2
import numpy as np
import torch
import torchvision  # Enable the original NMS function's native CPU TorchVision branch.
import ultralytics
from ultralytics.data.augment import LetterBox
from ultralytics.utils import DEFAULT_CFG_DICT
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes

if ultralytics.__version__!=ULTRALYTICS_VERSION:raise RuntimeError('Wrong Ultralytics version: '+ultralytics.__version__)
if not torchvision.extension._has_ops():
    raise RuntimeError('The native CPU TorchVision operators are unavailable.')

ALLOWED={
 'ultralytics.nn.tasks.DetectionModel',
 'ultralytics.nn.modules.block.Attention','ultralytics.nn.modules.block.Bottleneck',
 'ultralytics.nn.modules.block.C2PSA','ultralytics.nn.modules.block.C3k',
 'ultralytics.nn.modules.block.C3k2','ultralytics.nn.modules.block.DFL',
 'ultralytics.nn.modules.block.PSABlock','ultralytics.nn.modules.block.SPPF',
 'ultralytics.nn.modules.conv.Concat','ultralytics.nn.modules.conv.Conv',
 'ultralytics.nn.modules.conv.DWConv','ultralytics.nn.modules.head.Detect',
 'torch.nn.modules.activation.SiLU','torch.nn.modules.batchnorm.BatchNorm2d',
 'torch.nn.modules.container.ModuleList','torch.nn.modules.container.Sequential',
 'torch.nn.modules.conv.Conv2d','torch.nn.modules.linear.Identity',
 'torch.nn.modules.pooling.MaxPool2d','torch.nn.modules.upsampling.Upsample',
 'torch.Size','builtins.set','__builtin__.set',
}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def load_model(filename,device):
    if sha(filename)!=MODEL_SHA256:raise ValueError('Original checkpoint SHA256 mismatch.')
    needed=torch.serialization.get_unsafe_globals_in_checkpoint(filename)
    if set(needed)-ALLOWED:raise ValueError('Unexpected checkpoint types: '+str(set(needed)-ALLOWED))
    classes=[]
    for name in needed:
        module,attribute=name.rsplit('.',1)
        classes.append(getattr(importlib.import_module('builtins' if module=='__builtin__' else module),attribute))
    with torch.serialization.safe_globals(classes):checkpoint=torch.load(filename,map_location='cpu',weights_only=True)
    if checkpoint.get('version')!=ULTRALYTICS_VERSION:raise ValueError('Unexpected checkpoint source version.')
    net=(checkpoint.get('ema') or checkpoint['model']).float()
    head=net.model[-1]
    if head.nc != len(CLASSES) or head.nl != 3 or net.names != dict(enumerate(CLASSES)) or head.reg_max != 16:
        raise ValueError('Original YOLO11n architecture or layout category mapping differs.')
    args={**DEFAULT_CFG_DICT,**checkpoint.get('train_args',{})}
    if args.get('imgsz')!=SIDE:raise ValueError('Unexpected publisher input size.')
    net.args = args
    net.pt_path=str(filename);net.task='detect'
    # Exact compatibility updates in Ultralytics 8.3.202 load_checkpoint(fuse=False).
    if not hasattr(net,'stride'):net.stride=torch.tensor([32.])
    for module in net.modules():
        if hasattr(module,'inplace'):module.inplace=True
        elif isinstance(module,torch.nn.Upsample) and not hasattr(module,'recompute_scale_factor'):module.recompute_scale_factor=None
    original_parameters=sum(v.numel() for v in net.parameters())
    variance_inf=[]
    for name,module in net.named_modules():
        if isinstance(module,torch.nn.BatchNorm2d):
            value=module.running_var
            if torch.isnan(value).any() or (value<0).any():raise ValueError('Invalid original BN variance.')
            count=int(torch.isinf(value).sum())
            if count:variance_inf.append({'name':name,'positive_infinity_channels':count})
    # The original AutoBackend defaults to fuse=True. Execute the publisher library's own
    # CPU FP32 Conv+BN fusion before moving to MUSA, preserving the checkpoint file verbatim.
    net=net.eval().fuse(verbose=False)
    if any(not torch.isfinite(v).all() for v in net.state_dict().values()):
        raise ValueError('Non-finite fused inference state.')
    info={'checkpoint_version':checkpoint['version'],'checkpoint_date':checkpoint.get('date'),
          'architecture':'YOLO11n','names':net.names,'classes':head.nc,'head_levels':head.nl,
          'parameter_count':sum(v.numel() for v in net.parameters()),'train_image_size':args.get('imgsz'),
          'original_parameter_count':original_parameters,'fusion':True,
          'fusion_method':'Original Ultralytics8.3.202 BaseModel.fuse, CPU FP32 before GPU transfer; AutoBackend default',
          'original_running_variance_positive_infinity':variance_inf,
          'dtype':'float32','safe_checkpoint_globals':sorted(needed),'model_sha256':MODEL_SHA256}
    return net.eval().to(device),info

def preprocess(path):
    image=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if image is None:raise ValueError('Cannot decode real image: '+str(path))
    padded=LetterBox(new_shape=(SIDE,SIDE),auto=False,scale_fill=False,scaleup=True,stride=32)(image=image)
    array=np.ascontiguousarray(padded[:,:,::-1].transpose(2,0,1))[None].astype(np.float32)/np.float32(255)
    if array.shape!=(1,3,SIDE,SIDE):raise ValueError('Unexpected input shape.')
    return array,image.shape[:2]

def predictions(raw, original_shape, confidence=.001, iou=.7, max_detections=300):
    decoded = raw[0] if isinstance(raw, (tuple, list)) else raw
    if tuple(decoded.shape) != OUTPUT_SHAPE or decoded.dtype != torch.float32:
        raise ValueError('Unexpected FP32 output from the original YOLO11n detection head.')
    decoded = decoded.detach().cpu()
    if not torch.isfinite(decoded).all():
        raise FloatingPointError('Non-finite model forward output.')
    found = non_max_suppression(decoded, conf_thres=confidence, iou_thres=iou, nc=len(CLASSES),
                                max_det=max_detections, multi_label=True, max_time_img=30)[0]
    if len(found):
        scale_boxes((SIDE, SIDE), found[:, :4], original_shape)
    return found.numpy()
