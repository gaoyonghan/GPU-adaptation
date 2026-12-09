#!/usr/bin/env python3
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here/'vendor'))
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True);a=p.parse_args();data=here.parent.parents[3]/'dataset/ATR'
rows=sorted((json.loads(x) for x in (data/'evaluation_samples.jsonl').read_text().splitlines() if x.strip()),key=lambda x:x['sample_id']);rows=[r for r in rows if (a.run_dir/'masks'/(r['source_sample_id']+'.png')).exists()]
if not rows:raise ValueError('no predictions')
gt={'info':{'description':'ATR class-union Mask AP'},'images':[],'categories':[{'id':i,'name':str(i)} for i in range(18)],'annotations':[]};preds=[]
def rle(mask):
 r=mu.encode(np.asfortranarray(mask.astype(np.uint8)));r['counts']=r['counts'].decode('ascii');return r
for i,row in enumerate(rows,1):
 assets={x['role']:data/x['path'] for x in row['assets']}
 with Image.open(assets['mask']) as im:y=np.asarray(im,dtype=np.uint8)
 with Image.open(a.run_dir/'masks'/(row['source_sample_id']+'.png')) as im:pred=np.asarray(im,dtype=np.uint8)
 if y.shape!=pred.shape:raise ValueError('shape mismatch')
 valid=y!=255;h,w=y.shape;gt['images'].append({'id':i,'height':h,'width':w})
 for cid in sorted(set(np.unique(y[valid]).tolist())|set(np.unique(pred[valid]).tolist())):
  gm=valid&(y==cid);pm=valid&(pred==cid)
  if gm.any():
   e=rle(gm);gt['annotations'].append({'id':len(gt['annotations'])+1,'image_id':i,'category_id':cid,'segmentation':e,'area':int(gm.sum()),'bbox':mu.toBbox(e).tolist(),'iscrowd':0})
  if pm.any():preds.append({'image_id':i,'category_id':cid,'segmentation':rle(pm),'score':1.0})
c=COCO();c.dataset=gt;c.createIndex();d=c.loadRes(preds);e=COCOeval(c,d,'segm');e.evaluate();e.accumulate();e.summarize()
r={'metric':'derived_class_region_mask_ap','dataset':'ATR author_seed42_holdout','sample_count':len(rows),'mask_ap':float(e.stats[0]),'ap50':float(e.stats[1]),'ap75':float(e.stats[2]),'score_policy':'constant 1.0','note':'COCO AP for per-image class-union masks; not native instance AP'}
(a.run_dir/'mask_ap.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2),flush=True)
