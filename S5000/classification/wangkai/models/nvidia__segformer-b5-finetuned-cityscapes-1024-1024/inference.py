#!/usr/bin/env python3
import argparse, json, os, sys, time, tempfile, traceback
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

MODEL = Path(__file__).resolve().parent
DATA = MODEL.parents[3] / 'dataset/Cityscapes'
LABEL_IDS = [7,8,11,12,13,17,19,20,21,22,23,24,25,26,27,28,31,32,33]

def main():
 p=argparse.ArgumentParser(); p.add_argument('--device',default='musa:0'); p.add_argument('--limit',type=int); p.add_argument('--warmup',type=int,default=1); a=p.parse_args()
 if a.limit is not None and a.limit < 1: p.error('limit must be positive')
 import torch_musa
 if a.device!='musa:0' or not torch.musa.is_available() or torch.musa.device_count()!=1: raise RuntimeError('Select exactly one physical GPU using MUSA_VISIBLE_DEVICES')
 rows=[json.loads(x) for x in (DATA/'evaluation_samples.jsonl').read_text().splitlines() if x.strip()]
 if len(rows)!=500 or len({x['sample_id'] for x in rows})!=500: raise ValueError('Expected 500 unique validation samples')
 pairs=[]
 for row in rows:
  assets={x['role']:DATA/x['path'] for x in row['assets']}
  if row['split']!='val' or not assets['image'].is_file() or not assets['ground_truth'].is_file(): raise ValueError('Invalid or missing sample: '+row['sample_id'])
  pairs.append((row['sample_id'],assets['image'],assets['ground_truth']))
 if a.limit: pairs=pairs[:a.limit]
 (MODEL/'result').mkdir(exist_ok=True); run=Path(tempfile.mkdtemp(prefix='smoke_' if a.limit else 'cityscapes_val_',dir=MODEL/'result')); (run/'masks').mkdir()
 def write(name,obj): (run/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
 write('run_record.json',{'revision':'2c6f153e4c23c229e2fa2b188eb250607e030cd8','model':'nvidia/segformer-b5-finetuned-cityscapes-1024-1024','argv':sys.argv,'physical_gpu':os.getenv('MUSA_VISIBLE_DEVICES'),'dataset':str(DATA),'split':'val','precision':'float32','batch_size':1})
 write('status.json',{'state':'running','completed_images':0})
 try:
  import hashlib
  if hashlib.sha256((MODEL/'weights/pytorch_model.bin').read_bytes()).hexdigest()!='bdefc7b5bf4b548d347e6bcbe3ab1a0ff4370047211ae9e56c9e53dfb1f78033': raise ValueError('Checkpoint SHA256 mismatch')
  proc=SegformerImageProcessor.from_pretrained(MODEL/'weights',local_files_only=True)
  model,info=SegformerForSemanticSegmentation.from_pretrained(MODEL/'weights',local_files_only=True,output_loading_info=True)
  if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')): raise ValueError(str(info))
  if model.config.num_labels!=19: raise ValueError('Expected 19 classes')
  model.eval().to(a.device); hist=np.zeros((19,19),np.int64); forward=0; start=time.perf_counter(); lookup=np.full(256,255,np.uint8)
  for i,label in enumerate(LABEL_IDS): lookup[label]=i
  for i,(sample,img,mask) in enumerate(pairs):
   with Image.open(img) as im:
    image=im.convert('RGB'); size=(image.height,image.width); pixels=proc(images=image,return_tensors='pt')['pixel_values'].to(a.device)
   with Image.open(mask) as m: raw=np.asarray(m,dtype=np.uint8)
   if raw.shape!=size: raise ValueError('Size mismatch '+sample)
   gt=lookup[raw]
   with torch.inference_mode():
    if i==0:
     for _ in range(a.warmup): model(pixel_values=pixels)
    torch.musa.synchronize(); t=time.perf_counter(); logits=model(pixel_values=pixels).logits; torch.musa.synchronize(); forward+=time.perf_counter()-t
    pred=F.interpolate(logits,size=size,mode='bilinear',align_corners=False).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
   valid=gt!=255; hist+=np.bincount(19*gt[valid].astype(np.int64)+pred[valid],minlength=361).reshape(19,19)
   Image.fromarray(pred,mode='L').save(run/'masks'/(sample.replace(':','_')+'.png'))
   if (i+1)%25==0 or i+1==len(pairs): print(f'Processed {i+1}/{len(pairs)}',flush=True); write('status.json',{'state':'running','completed_images':i+1})
  diag=np.diag(hist); den=hist.sum(0)+hist.sum(1)-diag; present=den>0
  result={'task':'semantic segmentation','dataset':'Cityscapes val','images':len(pairs),'classes':19,'mean_iou':float((diag[present]/den[present]).mean()),'pixel_accuracy':float(diag.sum()/hist.sum()),'per_class_iou':[float(x/y) if y else None for x,y in zip(diag,den)],'elapsed_seconds':time.perf_counter()-start,'forward_seconds':forward,'mean_forward_ms_per_image':1000*forward/len(pairs),'timing_note':'MUSA synchronized forward only; excludes warmup, loading and resizing','ground_truth':'Cityscapes labelIds remapped to 19 train IDs; all others ignored','prediction_masks':'masks/*.png: train IDs 0..18','confusion_matrix':'confusion_matrix.npy'}
  np.save(run/'confusion_matrix.npy',hist); write('summary.json',result)
  import subprocess
  command=[sys.executable,'-I','-u',str(MODEL/'inference/mask_ap.py'),'--run-dir',str(run)]
  if a.limit: command.extend(['--limit',str(a.limit)])
  subprocess.run(command,check=True)
  write('status.json',{'state':'completed','completed_images':len(pairs)}); print(json.dumps(result,indent=2),flush=True)
 except BaseException as e:
  write('status.json',{'state':'failed','error':str(e),'error_type':type(e).__name__}); traceback.print_exc(); raise
if __name__=='__main__': main()
