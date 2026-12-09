"""Original Fuyucchi YOLOv8x6 weights with the checkpoint's Ultralytics 8.1.9 classes."""
from pathlib import Path
import hashlib
import importlib
import json
import os

ROOT=Path(__file__).resolve().parent
MODEL_SHA256='f3cdc1a6266347322439fd9b3c8f5a1222668eb10c8adf00e17b28c48b95213c'
ULTRALYTICS_VERSION='8.1.9'
SIDE=1280


def configure():
    config=ROOT.parent/'result/.cache/ultralytics_819'
    config.mkdir(parents=True,exist_ok=True)
    os.environ['YOLO_CONFIG_DIR']=str(config)
    os.environ['YOLO_AUTOINSTALL']='false'
    os.environ['YOLO_OFFLINE']='true'
    settings={'settings_version':'0.0.4','datasets_dir':str(ROOT/'data'),'weights_dir':str(ROOT/'model'),
              'runs_dir':str(ROOT/'results'),'uuid':hashlib.sha256(str(ROOT).encode()).hexdigest(),
              'sync':False,'api_key':'','openai_api_key':'',
              **{name:False for name in ['clearml','comet','dvc','hub','mlflow','neptune','raytune','tensorboard','wandb']}}
    (config/'settings.yaml').write_text(json.dumps(settings,indent=2)+'\n')


configure()
import cv2
import numpy as np
import torch
import ultralytics
from ultralytics.data.augment import LetterBox
from ultralytics.nn.modules import Detect,Segment,Pose,OBB
from ultralytics.utils import DEFAULT_CFG_DICT,DEFAULT_CFG_KEYS
from ultralytics.utils.ops import non_max_suppression,scale_boxes

if ultralytics.__version__!=ULTRALYTICS_VERSION:
    raise RuntimeError('Use the pinned original Ultralytics '+ULTRALYTICS_VERSION)

ALLOWED={
 'ultralytics.nn.tasks.DetectionModel',
 'ultralytics.nn.modules.block.Bottleneck','ultralytics.nn.modules.block.C2',
 'ultralytics.nn.modules.block.C2f','ultralytics.nn.modules.block.DFL','ultralytics.nn.modules.block.SPPF',
 'ultralytics.nn.modules.conv.Concat','ultralytics.nn.modules.conv.Conv','ultralytics.nn.modules.head.Detect',
 'ultralytics.utils.IterableSimpleNamespace','ultralytics.utils.loss.BboxLoss',
 'ultralytics.utils.loss.v8DetectionLoss','ultralytics.utils.tal.TaskAlignedAssigner',
 'torch.nn.modules.activation.SiLU','torch.nn.modules.batchnorm.BatchNorm2d',
 'torch.nn.modules.container.ModuleList','torch.nn.modules.container.Sequential',
 'torch.nn.modules.conv.Conv2d','torch.nn.modules.loss.BCEWithLogitsLoss',
 'torch.nn.modules.pooling.MaxPool2d','torch.nn.modules.upsampling.Upsample',
}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def load_model(filename,device):
    if sha(filename)!=MODEL_SHA256:raise ValueError('Original model SHA256 differs from the pinned publisher asset.')
    needed=torch.serialization.get_unsafe_globals_in_checkpoint(filename)
    if any(name not in ALLOWED for name in needed):
        raise ValueError('Unexpected serialized checkpoint types: '+', '.join(name for name in needed if name not in ALLOWED))
    classes=[]
    for name in needed:
        module,attribute=name.rsplit('.',1)
        classes.append(getattr(importlib.import_module(module),attribute))
    with torch.serialization.safe_globals(classes):
        checkpoint=torch.load(filename,map_location='cpu',weights_only=True)
    if checkpoint.get('version')!='8.1.9':raise ValueError('Unexpected original checkpoint version.')
    net=(checkpoint.get('ema') or checkpoint['model']).float()
    head=net.model[-1]
    if head.nc!=1 or head.nl!=4 or net.names!={0:'face'}:
        raise ValueError('Unexpected original YOLOv8x6 single-face detector.')
    args={**DEFAULT_CFG_DICT,**checkpoint.get('train_args',{})}
    net.args={key:value for key,value in args.items() if key in DEFAULT_CFG_KEYS}
    net.pt_path=str(filename);net.task='detect'
    # Same compatibility updates as Ultralytics 8.1.9 attempt_load_one_weight(fuse=False).
    for module in net.modules():
        if type(module) in (torch.nn.Hardswish,torch.nn.LeakyReLU,torch.nn.ReLU,torch.nn.ReLU6,torch.nn.SiLU,Detect,Segment,Pose,OBB):
            module.inplace=True
        elif type(module) is torch.nn.Upsample and not hasattr(module,'recompute_scale_factor'):
            module.recompute_scale_factor=None
    info={'checkpoint_version':checkpoint['version'],'checkpoint_date':checkpoint.get('date'),
          'architecture':'YOLOv8x6','names':net.names,'classes':head.nc,'head_levels':head.nl,
          'parameter_count':sum(value.numel() for value in net.parameters()),
          'train_image_size':args.get('imgsz'),'fusion':False,'dtype':'float32',
          'safe_checkpoint_globals':sorted(needed),'model_sha256':MODEL_SHA256}
    return net.eval().to(device),info


def preprocess(path):
    image=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if image is None:raise ValueError('Unable to decode real image: '+str(path))
    padded=LetterBox(new_shape=(SIDE,SIDE),auto=False,scaleFill=False,scaleup=True,stride=64)(image=image)
    array=np.ascontiguousarray(padded[:,:,::-1].transpose(2,0,1))[None].astype(np.float32)/np.float32(255)
    if array.shape!=(1,3,SIDE,SIDE):raise ValueError('Unexpected real preprocessed input shape.')
    return array,image.shape[:2]


def predictions(raw,original_shape,confidence=.001,iou=.6,max_detections=100):
    # Original Ultralytics NMS and real CPU TorchVision ops; model forward ran on the requested GPU.
    decoded=raw[0] if isinstance(raw,(list,tuple)) else raw
    result=non_max_suppression(decoded.detach().cpu(),conf_thres=confidence,iou_thres=iou,
                               nc=1,max_det=max_detections,multi_label=False,max_time_img=30)[0]
    if len(result):scale_boxes((SIDE,SIDE),result[:,:4],original_shape)
    return result.numpy()
