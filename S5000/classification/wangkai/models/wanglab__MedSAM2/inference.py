import sys,os,json,time
from pathlib import Path
R=Path('/home/ecs-user/model inference for GPU adaptation'); M=Path(__file__).resolve().parent
sys.path[:0]=[str(R/'classification/wk/environment/medsam2/site-packages'),str(M/'inference/MedSAM2')]
import numpy as np, torch
from PIL import Image
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
D=R/'dataset/CVC-ClinicDB'; O=M/'result'; O.mkdir(exist_ok=True)
model=build_sam2('configs/sam2.1_hiera_t512.yaml',str(M/'weights/MedSAM2_latest.pt'),device='musa:0',apply_postprocessing=False)
predictor=SAM2ImagePredictor(model, max_hole_area=0, max_sprinkle_area=0)
import argparse
a=argparse.ArgumentParser(); a.add_argument('--limit',type=int); opts=a.parse_args()
samples=[json.loads(x) for x in (D/'evaluation_samples.jsonl').read_text().splitlines()][:opts.limit]
gt={'images':[],'annotations':[],'categories':[{'id':1,'name':'polyp'}],'info':{}}; pred=[]; times=[]
for idx,s in enumerate(samples,1):
 assets={a['role']:a['path'] for a in s['assets']}; im=np.asarray(Image.open(D/assets['image']).convert('RGB')); mask=np.asarray(Image.open(D/assets['mask']).convert('L'))>0
 y,x=np.where(mask)
 if not len(x): continue
 box=np.array([x.min(),y.min(),x.max()+1,y.max()+1]); torch.musa.synchronize(); t=time.perf_counter()
 with torch.inference_mode():
  predictor.set_image(im); masks,scores,_=predictor.predict(box=box,multimask_output=False)
 torch.musa.synchronize(); times.append(time.perf_counter()-t)
 def enc(a):
  r=mu.encode(np.asfortranarray(a.astype(np.uint8))); r['counts']=r['counts'].decode(); return r
 gt['images'].append({'id':idx,'height':im.shape[0],'width':im.shape[1]}); gt['annotations'].append({'id':idx,'image_id':idx,'category_id':1,'segmentation':enc(mask),'area':int(mask.sum()),'bbox':[int(x.min()),int(y.min()),int(x.max()-x.min()+1),int(y.max()-y.min()+1)],'iscrowd':0})
 pred.append({'image_id':idx,'category_id':1,'segmentation':enc(masks[0]),'score':float(scores[0])})
 print(f'{idx}/{len(samples)}',flush=True)
(O/'ground_truth.json').write_text(json.dumps(gt)); (O/'predictions.json').write_text(json.dumps(pred)); c=COCO(str(O/'ground_truth.json')); d=c.loadRes(str(O/'predictions.json')); e=COCOeval(c,d,'segm'); e.evaluate(); e.accumulate(); e.summarize()
result={'dataset':'CVC-ClinicDB test','images':len(times),'metric':'COCO Mask AP IoU 0.50:0.95','mask_ap_percent':float(e.stats[0]*100),'total_seconds':sum(times),'prompt':'ground-truth bounding box','device':'musa:0','precision':'float32','checkpoint':'MedSAM2_latest.pt'}
(O/'metrics.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result),flush=True)
