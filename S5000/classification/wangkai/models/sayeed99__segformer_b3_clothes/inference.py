#!/usr/bin/env python3
import argparse,hashlib,json,os,sys,tempfile,time,traceback,subprocess
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import SegformerImageProcessor,SegformerForSemanticSegmentation

MODEL=Path(__file__).resolve().parent
ROOT=MODEL.parents[3]
DATA=ROOT/'dataset/ATR'
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  while b:=f.read(4*1024*1024):h.update(b)
 return h.hexdigest()
def write(p,data):
 t=p.with_suffix(p.suffix+'.partial');t.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n');t.replace(p)
def main():
 p=argparse.ArgumentParser();p.add_argument('--device',default='musa:0');p.add_argument('--limit',type=int);p.add_argument('--warmup',type=int,default=1);a=p.parse_args()
 if a.limit is not None and a.limit<1:p.error('limit must be positive')
 if a.warmup<0:p.error('warmup must be nonnegative')
 import torch_musa
 if a.device!='musa:0' or torch.musa.device_count()!=1 or not torch.musa.is_available():raise ValueError('Set MUSA_VISIBLE_DEVICES to exactly one GPU and use musa:0')
 source=DATA/'evaluation_samples.jsonl';source_hash=sha(source)
 if source_hash!='3c75ca90895e19f67fe273d3f101e0b339a58c57711dfca33645aded2f1474b6':raise ValueError('ATR validation manifest hash mismatch')
 rows=[json.loads(x) for x in source.read_text().splitlines()]
 if len(rows)!=107 or len({r['sample_id'] for r in rows})!=107:raise ValueError('Invalid ATR holdout')
 if a.limit:rows=rows[:a.limit]
 weights=MODEL/'weights'
 if sha(weights/'model.safetensors')!='f70ae566c5773fb335796ebaa8acc924ac25eb97222c2b2967d44d2fc11568e6':raise ValueError('Model checkpoint checksum mismatch')
 out=Path(tempfile.mkdtemp(prefix='smoke_' if a.limit else 'atr_holdout_',dir=MODEL/'result'));(out/'masks').mkdir();(out/'probabilities').mkdir()
 write(out/'run_record.json',{'model':'sayeed99/segformer_b3_clothes','revision':'6c12f0e4edd353fb65d4e3f9d90fdabaefea6d9e','dataset':'ATR author_seed42_holdout','manifest_sha256':source_hash,'samples':len(rows),'device':a.device,'physical_gpu':os.getenv('MUSA_VISIBLE_DEVICES'),'precision':'float32','argv':sys.argv})
 write(out/'status.json',{'state':'running','completed_images':0})
 try:
  processor=SegformerImageProcessor.from_pretrained(weights,local_files_only=True)
  model,info=SegformerForSemanticSegmentation.from_pretrained(weights,local_files_only=True,output_loading_info=True)
  if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):raise ValueError(str(info))
  if model.config.num_labels!=18:raise ValueError('Expected 18 classes')
  model.eval().to(a.device);torch.musa.synchronize();hist=np.zeros((18,18),dtype=np.int64);forward=0;start=time.perf_counter()
  for i,row in enumerate(rows):
   assets={x['role']:DATA/x['path'] for x in row['assets']};name=row['source_sample_id']
   if Path(name).name!=name:raise ValueError('Invalid sample ID')
   with Image.open(assets['image']) as im:image=im.convert('RGB');size=(image.height,image.width);pixels=processor(images=image,return_tensors='pt')['pixel_values'].to(a.device)
   with Image.open(assets['mask']) as im:gt=np.asarray(im,dtype=np.int64)
   if gt.shape!=size or np.any((gt>=18)&(gt!=255)):raise ValueError('Invalid annotation '+name)
   with torch.inference_mode():
    if i==0:
     for _ in range(a.warmup):model(pixel_values=pixels)
    torch.musa.synchronize();t=time.perf_counter();logits=model(pixel_values=pixels).logits;torch.musa.synchronize();forward+=time.perf_counter()-t
    prob=F.interpolate(logits,size=size,mode='bilinear',align_corners=False).softmax(dim=1)[0]
    pred=prob.argmax(0).cpu().numpy().astype(np.uint8)
    class_scores=prob.flatten(1).mean(1).cpu().numpy()
   valid=gt!=255;hist+=np.bincount(18*gt[valid]+pred[valid],minlength=324).reshape(18,18)
   Image.fromarray(pred).save(out/'masks'/(name+'.png'))
   np.savez_compressed(out/'probabilities'/(name+'.npz'),class_mean_probability=class_scores)
   if (i+1)%20==0 or i+1==len(rows):print(f'Processed {i+1}/{len(rows)}',flush=True);write(out/'status.json',{'state':'running','completed_images':i+1})
  if sha(source)!=source_hash:raise RuntimeError('ATR manifest changed')
  diag=np.diag(hist);den=hist.sum(0)+hist.sum(1)-diag;valid=den>0
  result={'model':'sayeed99/segformer_b3_clothes','dataset':'ATR author_seed42_holdout','images':len(rows),'classes':18,'mean_iou':float((diag[valid]/den[valid]).mean()),'pixel_accuracy':float(diag.sum()/hist.sum()),'precision':'float32','device':a.device,'physical_gpu':os.getenv('MUSA_VISIBLE_DEVICES'),'forward_seconds':forward,'mean_forward_ms_per_image':forward*1000/len(rows),'elapsed_seconds':time.perf_counter()-start,'preprocessing':processor.to_dict(),'postprocess':'bilinear logits resize to original size; argmax','mask_labels':'0..17; 255 ignored if present','mask_ap':'not computed','timing_note':'MUSA synchronized forward only; excludes warmup, transfer, preprocessing and postprocessing'}
  np.save(out/'confusion_matrix.npy',hist);write(out/'summary.json',result);write(out/'status.json',{'state':'evaluating_mask_ap','completed_images':len(rows)});subprocess.run([sys.executable,str(MODEL/'inference/mask_ap.py'),'--run-dir',str(out)],check=True);result['mask_ap']=json.loads((out/'mask_ap.json').read_text())['mask_ap'];write(out/'summary.json',result);write(out/'status.json',{'state':'completed','completed_images':len(rows)});print(json.dumps(result,indent=2),flush=True)
 except BaseException as e:
  write(out/'status.json',{'state':'failed','error':str(e),'error_type':type(e).__name__});traceback.print_exc();raise
if __name__=='__main__':main()
