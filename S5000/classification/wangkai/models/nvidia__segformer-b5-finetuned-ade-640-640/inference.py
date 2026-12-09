#!/usr/bin/env python3
import argparse, json, os, sys, time, tempfile, traceback
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

MODEL=Path(__file__).resolve().parent
ROOT=MODEL.parents[3]
DATA=ROOT/'dataset/ADE20K'

def main():
 p=argparse.ArgumentParser();p.add_argument('--device',default='musa:0');p.add_argument('--limit',type=int);p.add_argument('--warmup',type=int,default=1);a=p.parse_args()
 if a.limit is not None and a.limit<1:p.error('limit must be positive')
 import torch_musa
 if a.device!='musa:0' or torch.musa.device_count()!=1 or not torch.musa.is_available():raise RuntimeError('Select exactly one physical GPU with MUSA_VISIBLE_DEVICES and use musa:0')
 pairs=sorted((DATA/'images/validation').glob('*.jpg'))
 masks=DATA/'annotations/validation'
 if len(pairs)!=2000 or any(not (masks/(x.stem+'.png')).is_file() for x in pairs):raise RuntimeError('ADE20K validation image/mask pairing incomplete')
 if a.limit:pairs=pairs[:a.limit]
 run=Path(tempfile.mkdtemp(prefix='smoke_' if a.limit else 'ade20k_val_',dir=MODEL/'result'));(run/'masks').mkdir()
 status=run/'status.json'
 def write(name,obj):(run/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
 write('run_record.json',{'model':'nvidia/segformer-b5-finetuned-ade-640-640','revision':'739f5d4692954e4a185eac280dec1ba5a7d52f1d','argv':sys.argv,'physical_gpu':os.getenv('MUSA_VISIBLE_DEVICES'),'dataset':str(DATA),'split':'validation','precision':'float32'})
 write('status.json',{'state':'running','completed_images':0})
 try:
  import hashlib
  h=hashlib.sha256()
  with (MODEL/'weights/pytorch_model.bin').open('rb') as f:
   while chunk:=f.read(4*1024*1024):h.update(chunk)
  if h.hexdigest()!='a3dbf2d7a9912203078f304d88df8cfee9fd752ca2d2413f82036bdb02c5e7df':raise ValueError('Checkpoint hash mismatch')
  processor=SegformerImageProcessor.from_pretrained(MODEL/'weights',local_files_only=True)
  model,info=SegformerForSemanticSegmentation.from_pretrained(MODEL/'weights',local_files_only=True,output_loading_info=True)
  if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):raise ValueError(str(info))
  if model.config.num_labels!=150:raise ValueError('Expected ADE20K 150 classes')
  model.eval().to(a.device);hist=np.zeros((150,150),dtype=np.int64);forward=0;start=time.perf_counter()
  for i,path in enumerate(pairs):
   with Image.open(path) as im:image=im.convert('RGB');size=(image.height,image.width);pixels=processor(images=image,return_tensors='pt')['pixel_values'].to(a.device)
   with Image.open(masks/(path.stem+'.png')) as ann:gt=np.asarray(ann,dtype=np.int64)
   if gt.shape!=size or gt.min()<0 or gt.max()>150:raise ValueError('Invalid ADE20K mask '+path.name)
   with torch.inference_mode():
    if i==0:
     for _ in range(a.warmup):model(pixel_values=pixels)
    torch.musa.synchronize();t=time.perf_counter();logits=model(pixel_values=pixels).logits;torch.musa.synchronize();forward+=time.perf_counter()-t
    pred=F.interpolate(logits,size=size,mode='bilinear',align_corners=False).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
   valid=gt>0;actual=gt[valid]-1;pr=pred[valid];hist+=np.bincount(150*actual+pr,minlength=22500).reshape(150,150)
   Image.fromarray(pred,mode='L').save(run/'masks'/(path.stem+'.png'))
   if (i+1)%100==0 or i+1==len(pairs):
    print(f'Processed {i+1}/{len(pairs)}',flush=True);write('status.json',{'state':'running','completed_images':i+1})
  diag=np.diag(hist);den=hist.sum(0)+hist.sum(1)-diag;valid=den>0
  result={'task':'semantic segmentation','dataset':'ADE20K validation','images':len(pairs),'classes':150,'mean_iou':float((diag[valid]/den[valid]).mean()),'pixel_accuracy':float(diag.sum()/hist.sum()),'elapsed_seconds':time.perf_counter()-start,'forward_seconds':forward,'mean_forward_ms_per_image':1000*forward/len(pairs),'timing_note':'MUSA synchronized forward only; excludes warmup, loading and resize','ignore_label':'original ADE20K label 0 ignored; labels 1..150 mapped to 0..149','prediction_masks':'masks/*.png, IDs 0..149','confusion_matrix':'confusion_matrix.npy'}
  np.save(run/'confusion_matrix.npy',hist);write('summary.json',result)
  import subprocess
  command=[sys.executable,'-I','-u',str(MODEL/'inference/mask_ap.py'),'--run-dir',str(run)]
  if a.limit: command.extend(['--limit',str(a.limit)])
  subprocess.run(command,check=True)
  write('status.json',{'state':'completed','completed_images':len(pairs)});print(json.dumps(result,indent=2),flush=True)
 except BaseException as e:
  write('status.json',{'state':'failed','error':str(e),'error_type':type(e).__name__});traceback.print_exc();raise
if __name__=='__main__':main()
