#!/usr/bin/env python3
"""COCO class-union mask AP for saved ADE20K predictions; CPU only."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'vendor'))
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

def main():
 p=argparse.ArgumentParser(); p.add_argument('--run-dir',type=Path,required=True); p.add_argument('--limit',type=int); a=p.parse_args()
 model=here.parent; data=model.parents[3]/'dataset/ADE20K'
 rows=sorted((json.loads(x) for x in (data/'evaluation_samples.jsonl').read_text().splitlines() if x.strip()),key=lambda r:r['sample_id'])
 if len(rows)!=2000: raise ValueError('Expected 2000 validation samples')
 if a.limit: rows=rows[:a.limit]
 gt={'info':{'description':'class-region union masks, constant-score proxy'},'images':[],'categories':[{'id':i,'name':str(i)} for i in range(150)],'annotations':[]}; preds=[]
 def rle(mask):
  result=mask_utils.encode(np.asfortranarray(mask.astype(np.uint8))); result['counts']=result['counts'].decode('ascii'); return result
 start=time.perf_counter()
 for image_id,row in enumerate(rows,1):
  stem=row['source_sample_id']; ann=data/row['metadata']['ground_truth']; prediction=a.run_dir/'masks'/(stem+'.png')
  with Image.open(ann) as im: raw=np.asarray(im,dtype=np.uint8)
  with Image.open(prediction) as im: pred=np.asarray(im,dtype=np.uint8)
  if raw.shape!=pred.shape: raise ValueError('shape mismatch '+stem)
  valid=raw>0; h,w=raw.shape
  gt['images'].append({'id':image_id,'width':w,'height':h})
  actual=np.unique(raw[valid]).astype(int)-1; predicted=np.unique(pred[valid]).astype(int)
  for cid in sorted(set(actual)|set(predicted)):
   if cid<0 or cid>=150: raise ValueError('invalid category')
   gm=valid & (raw==cid+1); pm=valid & (pred==cid)
   if gm.any():
    enc=rle(gm); gt['annotations'].append({'id':len(gt['annotations'])+1,'image_id':image_id,'category_id':cid,'segmentation':enc,'area':int(gm.sum()),'bbox':mask_utils.toBbox(enc).tolist(),'iscrowd':0})
   if pm.any(): preds.append({'image_id':image_id,'category_id':cid,'segmentation':rle(pm),'score':1.0})
  if image_id%100==0: print(f'Prepared {image_id}/{len(rows)}',flush=True)
 coco=COCO(); coco.dataset=gt; coco.createIndex(); dt=coco.loadRes(preds)
 evaluator=COCOeval(coco,dt,'segm'); evaluator.params.imgIds=[x['id'] for x in gt['images']]; evaluator.params.useCats=1; evaluator.evaluate(); evaluator.accumulate(); evaluator.summarize()
 result={'metric':'derived_class_region_mask_ap','dataset':'ADE20K validation','sample_count':len(rows),'mask_ap':float(evaluator.stats[0]),'ap50':float(evaluator.stats[1]),'ap75':float(evaluator.stats[2]),'score_policy':'constant 1.0','sort':'lexicographic sample_id','ground_truth_regions':len(gt['annotations']),'prediction_regions':len(preds),'elapsed_seconds':time.perf_counter()-start,'note':'COCO segmentation AP on per-image class-union masks with ignored pixels removed; not native instance AP'}
 (a.run_dir/'mask_ap.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__': main()
