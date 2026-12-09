#!/usr/bin/env python3
"""COCO val2017 instance Mask AP evaluation on one MUSA GPU."""
import argparse,json,os,sys,time,statistics
from pathlib import Path
ROOT=Path("/home/ecs-user/model inference for GPU adaptation")
MD=ROOT/"classification/wk/models/tue-mps__coco_panoptic_eomt_large_640"
DD=ROOT/"dataset/COCO"
sys.path.insert(0,str(ROOT/"classification/wk/environment/tue-mps-eomt/site-packages"))
import numpy as np, torch
from PIL import Image
import torch.nn.functional as F
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mu
from transformers import AutoImageProcessor,EomtForUniversalSegmentation
from transformers.models.eomt.image_processing_eomt import get_target_size

def main():
 p=argparse.ArgumentParser()
 p.add_argument("--device",default="musa:0")
 p.add_argument("--limit",type=int,default=0)
 p.add_argument("--score-threshold",type=float,default=0.0)
 p.add_argument("--batch-size",type=int,default=4)
 p.add_argument("--precision",choices=["float32","float16"],default="float16")
 p.add_argument("--no-resume",action="store_true")
 a=p.parse_args()
 os.environ.setdefault("MUSA_VISIBLE_DEVICES","5")
 if not torch.musa.is_available(): raise RuntimeError("MUSA unavailable")
 dev=torch.device(a.device); out=MD/"result"; out.mkdir(parents=True,exist_ok=True)
 stamp=time.strftime("%Y%m%d_%H%M%S")
 cache=out/"predictions_coco_instances.jsonl"; detfile=out/"predictions_coco_instances.json"
 ann=DD/"annotations_trainval2017/annotations/instances_val2017.json"
 samples=[json.loads(x) for x in (DD/"evaluation_samples.jsonl").read_text().splitlines() if x.strip()]
 samples=[s for s in samples if s.get("split")=="val2017"]
 if a.limit: samples=samples[:a.limit]
 coco=COCO(str(ann)); image_ids={int(i["id"]) for i in coco.dataset["images"]}
 categories={x["name"].strip().lower():int(x["id"]) for x in coco.dataset["categories"]}
 t=time.perf_counter()
 processor=AutoImageProcessor.from_pretrained(str(MD/"weights"),local_files_only=True)
 model=EomtForUniversalSegmentation.from_pretrained(str(MD/"weights"),local_files_only=True,use_safetensors=True)
 dtype=torch.float16 if a.precision=="float16" else torch.float32
 model.to(device=dev,dtype=dtype).eval(); torch.musa.synchronize(); load_s=time.perf_counter()-t
 id2label={int(k):v.strip().lower() for k,v in model.config.id2label.items()}
 labelmap={i:categories[n] for i,n in id2label.items() if n in categories}
 thingids=set(labelmap)
 if len(labelmap)!=len(categories): raise RuntimeError("COCO category name mapping incomplete")
 done={}
 if cache.exists() and not a.no_resume:
  for line in cache.read_text().splitlines():
   if line.strip():
    v=json.loads(line); done[int(v["image_id"])]=v["detections"]
 todo=[s for s in samples if int(s["source_sample_id"]) not in done]
 forward=[]; pipeline=[]; t_all=time.perf_counter()
 log=out/f"run_{stamp}.jsonl"
 with cache.open("w" if a.no_resume or not done else "a") as cf, log.open("w") as lf:
  for start in range(0,len(todo),a.batch_size):
   batch=todo[start:start+a.batch_size]; tic=time.perf_counter()
   ims=[Image.open(DD/s["metadata"]["image"]).convert("RGB") for s in batch]
   inputs=processor(images=ims,return_tensors="pt")
   inputs={k:v.to(device=dev,dtype=dtype) for k,v in inputs.items() if torch.is_tensor(v)}
   torch.musa.synchronize(); t0=time.perf_counter()
   with torch.inference_mode(): outputs=model(**inputs)
   torch.musa.synchronize(); fw=time.perf_counter()-t0
   # COCO instance AP requires independent query masks. The HF instance
   # postprocessor merges overlapping queries into one exclusive label map,
   # which discards valid overlapping object masks; reproduce its resize,
   # class confidence and mask confidence, but retain each query separately.
   target_sizes=[(im.height,im.width) for im in ims]
   output_size=get_target_size(processor.size)
   mask_logits=F.interpolate(outputs.masks_queries_logits, size=output_size, mode="bilinear")
   mask_probs=processor.unpad_image(mask_logits,target_sizes,processor.size)
   cls=outputs.class_queries_logits.softmax(dim=-1)[...,:-1]
   class_scores,class_ids=cls.max(-1)
   for bi,(s,im,mp) in enumerate(zip(batch,ims,mask_probs)):
    iid=int(s["source_sample_id"]); ds=[]
    bin_masks=(mp>0)
    mask_scores=(mp.sigmoid()*bin_masks).flatten(1).sum(1)/(bin_masks.flatten(1).sum(1)+1e-6)
    scores=class_scores[bi]*mask_scores
    cats=class_ids[bi]
    for qi in range(mp.shape[0]):
     lid=int(cats[qi].item()); score=float(scores[qi].item())
     if lid not in thingids or score<a.score_threshold: continue
     mask=np.asfortranarray(bin_masks[qi].to(torch.uint8).cpu().numpy())
     if not mask.any(): continue
     rle=mu.encode(mask); rle["counts"]=rle["counts"].decode("ascii")
     ds.append({"image_id":iid,"category_id":labelmap[lid],"segmentation":rle,"score":round(score,6)})
    done[iid]=ds; cf.write(json.dumps({"image_id":iid,"detections":ds},separators=(",",":"))+"\n")
    forward.append(fw/len(batch)); pipeline.append((time.perf_counter()-tic)/len(batch))
    lf.write(json.dumps({"image_id":iid,"forward_seconds":fw/len(batch),"pipeline_seconds":pipeline[-1]})+"\n")
   cf.flush()
   if (start+len(batch))%50==0 or start+len(batch)==len(todo): print(f"processed {len(done):,}/{len(samples):,}; batch_forward={fw:.3f}s ({fw/len(batch):.3f}s/image)",flush=True)
 detections=[d for iid in sorted(done) for d in done[iid]]
 detfile.write_text(json.dumps(detections,separators=(",",":")))
 if not detections: raise RuntimeError("No instance detections; Mask AP cannot be computed")
 dt=coco.loadRes(str(detfile)); ev=COCOeval(coco,dt,"segm")
 ev.params.imgIds=sorted(int(s["source_sample_id"]) for s in samples)
 ev.evaluate(); ev.accumulate(); ev.summarize()
 metrics={
  "model":"tue-mps/coco_panoptic_eomt_large_640","dataset":"COCO val2017","split":"val2017",
  "sample_count":len(samples),"metric":"COCO instance segmentation Mask AP (IoU=0.50:0.95)",
  "mask_ap_percent":float(ev.stats[0]*100),"detections":len(detections),
  "class_mapping":"EoMT COCO thing labels matched by name to instances_val2017.json",
  "score_threshold":a.score_threshold,"precision":a.precision,"batch_size":a.batch_size,"device":str(dev),"model_load_seconds":load_s,
  "measured_forward_seconds":sum(forward),"mean_forward_ms":statistics.mean(forward)*1000 if forward else None,
  "measured_pipeline_seconds":sum(pipeline),"evaluation_wall_seconds":time.perf_counter()-t_all,
  "completed_at":time.strftime("%Y-%m-%d %H:%M:%S"),"predictions_file":detfile.name,"cache_file":cache.name,"run_log":log.name,
  "note":"Forward excludes image decode/preprocess and COCO evaluation; pipeline includes decode, preprocessing, forward, and native postprocess."
 }
 (out/"metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+"\n")
 (out/f"inference_time_{stamp}.json").write_text(json.dumps({k:metrics[k] for k in ("sample_count","model_load_seconds","measured_forward_seconds","mean_forward_ms","measured_pipeline_seconds","evaluation_wall_seconds","device")},indent=2)+"\n")
 print(json.dumps(metrics,ensure_ascii=False,indent=2),flush=True)
if __name__=="__main__": main()

