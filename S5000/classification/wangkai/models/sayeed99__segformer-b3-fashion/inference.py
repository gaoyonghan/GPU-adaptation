#!/usr/bin/env python3
import os,sys,json,time,tempfile,hashlib,contextlib,io,traceback
from pathlib import Path
import numpy as np
from PIL import Image
import torch,torch_musa
import torch.nn.functional as F
from transformers import SegformerImageProcessor,SegformerForSemanticSegmentation
M=Path(__file__).resolve().parent; D=M.parents[3]/'dataset/ATR';sys.path.insert(0,str(M/'inference/vendor'))
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
# Common garment categories; unknown predictions map to 255.
# ATR IDs verified from mattmdjaga/segformer_b2_clothes config.
GROUPS=[('hat',[1],[15]),('sunglasses',[3],[14]),('skirt',[5],[9]),('pants',[6],[7]),('dress',[7],[11]),('belt',[8],[20]),('shoe',[9,10],[24]),('bag',[16],[25]),('scarf',[17],[26])]
def enc(x):
 r=mu.encode(np.asfortranarray(x.astype(np.uint8)));r['counts']=r['counts'].decode('ascii');return r
def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--limit',type=int);a=p.parse_args()
 if a.limit is not None and a.limit<1:p.error('limit must be positive')
 if not torch.musa.is_available() or torch.musa.device_count()!=1:raise RuntimeError('Select one physical GPU via MUSA_VISIBLE_DEVICES')
 rows=[json.loads(x) for x in (D/'evaluation_samples.jsonl').read_text().splitlines() if x.strip()]
 if len(rows)!=107:raise ValueError('ATR holdout must contain 107 samples')
 if a.limit: rows=rows[:a.limit]
 run=Path(tempfile.mkdtemp(prefix='smoke_' if a.limit else 'atr_',dir=M/'result'));(run/'masks').mkdir()
 def write(n,obj):(run/n).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
 write('status.json',{'state':'running','completed':0})
 try:
  proc=SegformerImageProcessor.from_pretrained(M/'weights',local_files_only=True,use_fast=False)
  model,info=SegformerForSemanticSegmentation.from_pretrained(M/'weights',local_files_only=True,output_loading_info=True)
  if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):raise ValueError(str(info))
  if model.config.num_labels!=47:raise ValueError('Expected 47 model classes')
  model.eval().to('musa:0');gt={'info':{'description':'ATR matching garment categories, class-union proxy'},'images':[],'categories':[{'id':i+1,'name':g[0]} for i,g in enumerate(GROUPS)],'annotations':[]};preds=[];tforward=0
  write('run_record.json',{'model':'sayeed99/segformer-b3-fashion','revision':'e2474a9e7643d349ac6c525549b736b736e7e216','device':os.getenv('MUSA_VISIBLE_DEVICES'),'dataset':'ATR author_seed42_holdout','groups':GROUPS,'note':'Only pixels with supported ATR labels are evaluated; everything else is ignored. Constant score 1; partial proxy, not full 47-class AP.'})
  for i,row in enumerate(rows):
   assets={x['role']:D/x['path'] for x in row['assets']};name=row['source_sample_id']
   with Image.open(assets['image']) as im:image=im.convert('RGB');size=(image.height,image.width);x=proc(images=image,return_tensors='pt')['pixel_values'].to('musa:0')
   with Image.open(assets['mask']) as im:y=np.asarray(im,dtype=np.uint8)
   if y.shape!=size:raise ValueError('mask mismatch')
   with torch.inference_mode():
    if i==0:model(pixel_values=x)
    torch.musa.synchronize();t=time.perf_counter();logits=model(pixel_values=x).logits;torch.musa.synchronize();tforward+=time.perf_counter()-t
    pred=F.interpolate(logits,size=size,mode='bilinear',align_corners=False).argmax(1)[0].cpu().numpy().astype(np.uint8)
   Image.fromarray(pred).save(run/'masks'/(name+'.png'));valid=np.isin(y,[v for _,ids,_ in GROUPS for v in ids]);h,w=y.shape;gt['images'].append({'id':i+1,'height':h,'width':w})
   for j,(label,atr,mod) in enumerate(GROUPS,1):
    gm=valid & np.isin(y,atr);pm=valid & np.isin(pred,mod)
    if gm.any():
     r=enc(gm);gt['annotations'].append({'id':len(gt['annotations'])+1,'image_id':i+1,'category_id':j,'segmentation':r,'area':int(gm.sum()),'bbox':mu.toBbox(r).tolist(),'iscrowd':0})
    if pm.any():preds.append({'image_id':i+1,'category_id':j,'segmentation':enc(pm),'score':1.0})
   if (i+1)%20==0 or i+1==len(rows):print(f'Processed {i+1}/{len(rows)}',flush=True);write('status.json',{'state':'running','completed':i+1})
  with contextlib.redirect_stdout(io.StringIO()):
   c=COCO();c.dataset=gt;c.createIndex();res=c.loadRes(preds);ev=COCOeval(c,res,'segm');ev.evaluate();ev.accumulate();ev.summarize()
  result={'model':'sayeed99/segformer-b3-fashion','dataset':'ATR author_seed42_holdout','images':len(rows),'metric':'partial class-region Mask AP','mask_ap':float(ev.stats[0]),'ap50':float(ev.stats[1]),'mean_forward_ms_per_image':1000*tforward/len(rows),'forward_seconds':tforward,'gt_regions':len(gt['annotations']),'prediction_regions':len(preds),'notes':'Nine mapped categories; unsupported GT pixels ignored; fixed prediction score 1.0. External proxy, not full model or official Fashion AP.'}
  write('summary.json',result);write('status.json',{'state':'completed','completed':len(rows)});print(json.dumps(result,indent=2),flush=True)
 except BaseException as exc:
  write('status.json',{'state':'failed','error':str(exc)});traceback.print_exc();raise
if __name__=='__main__':main()
