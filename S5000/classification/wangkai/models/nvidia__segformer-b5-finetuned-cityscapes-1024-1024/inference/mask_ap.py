#!/usr/bin/env python3
import argparse,contextlib,io,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
here=Path(__file__).resolve().parent; sys.path.insert(0,str(here/'vendor'))
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
def main():
 p=argparse.ArgumentParser(); p.add_argument('--run-dir',type=Path,required=True); p.add_argument('--limit',type=int); a=p.parse_args()
 data=here.parent.parents[3]/'dataset/Cityscapes'; rows=sorted((json.loads(x) for x in (data/'evaluation_samples.jsonl').read_text().splitlines() if x.strip()),key=lambda r:r['sample_id'])
 if len(rows)!=500: raise ValueError('Expected 500 validation samples')
 if a.limit: rows=rows[:a.limit]
 lookup=np.full(256,255,np.uint8)
 for i,c in enumerate([7,8,11,12,13,17,19,20,21,22,23,24,25,26,27,28,31,32,33]): lookup[c]=i
 gt={'info':{'description':'semantic class-region AP'},'images':[],'categories':[{'id':i,'name':str(i)} for i in range(19)],'annotations':[]}; preds=[]; start=time.time()
 def enc(m):
  e=mu.encode(np.asfortranarray(m.astype(np.uint8))); e['counts']=e['counts'].decode('ascii'); return e
 for idx,row in enumerate(rows,1):
  assets={v['role']:data/v['path'] for v in row['assets']}
  with Image.open(assets['ground_truth']) as im: raw=np.asarray(im,dtype=np.uint8)
  with Image.open(a.run_dir/'masks'/(row['sample_id'].replace(':','_')+'.png')) as im: pred=np.asarray(im,dtype=np.uint8)
  if raw.shape!=pred.shape: raise ValueError('shape mismatch '+row['sample_id'])
  ground=lookup[raw]; valid=ground!=255; h,w=raw.shape; gt['images'].append({'id':idx,'width':w,'height':h})
  for cid in sorted(set(np.unique(ground[valid]).tolist())|set(np.unique(pred[valid]).tolist())):
   if not 0<=cid<19: raise ValueError('invalid category')
   gm=valid & (ground==cid); pm=valid & (pred==cid)
   if gm.any():
    e=enc(gm); gt['annotations'].append({'id':len(gt['annotations'])+1,'image_id':idx,'category_id':cid,'segmentation':e,'area':int(gm.sum()),'bbox':mu.toBbox(e).tolist(),'iscrowd':0})
   if pm.any(): preds.append({'image_id':idx,'category_id':cid,'segmentation':enc(pm),'score':1.0})
  if idx%50==0: print(f'Mask AP prepared {idx}/{len(rows)}',flush=True)
 with contextlib.redirect_stdout(io.StringIO()):
  c=COCO(); c.dataset=gt; c.createIndex(); d=c.loadRes(preds); e=COCOeval(c,d,'segm'); e.params.imgIds=[im['id'] for im in gt['images']]; e.params.useCats=1; e.evaluate(); e.accumulate(); e.summarize()
 result={'metric':'derived_class_region_mask_ap','dataset':'Cityscapes val','sample_count':len(rows),'mask_ap':float(e.stats[0]),'ap50':float(e.stats[1]),'ap75':float(e.stats[2]),'score_policy':'constant 1.0','sort':'lexicographic sample_id','ground_truth_regions':len(gt['annotations']),'prediction_regions':len(preds),'elapsed_seconds':time.time()-start,'note':'Class-region proxy, not native instance AP'}
 (a.run_dir/'mask_ap.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__': main()
