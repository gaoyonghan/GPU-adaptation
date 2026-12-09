#!/usr/bin/env python3
import argparse,json,os,sys,tempfile,traceback,subprocess,time
from pathlib import Path
from types import SimpleNamespace
sys.dont_write_bytecode=True
import numpy as np,torch
from PIL import Image
from transformers import AutoImageProcessor,BeitForSemanticSegmentation
P=Path(__file__).resolve().parent
ROOT=P.parents[3]
sys.path.insert(0,str(P/"inference"))
from run_record import capture_output,resolve_result_dir,write_json,update_status,timestamp

def run(a,out):
    subprocess.run([sys.executable,"-I","-B",str(P/"inference/download_weights.py")],check=True)
    import torch_musa
    if a.device!="musa:0" or not torch.musa.is_available() or torch.musa.device_count()!=1:raise ValueError("Select exactly one GPU with MUSA_VISIBLE_DEVICES and use musa:0")
    torch.backends.musa.matmul.allow_tf32=False
    torch.backends.mudnn.allow_tf32=False
    img=a.input/"images/validation";gt=a.input/"annotations/validation"
    images=sorted(img.glob("*.jpg"))
    if len(images)!=2000 or {p.stem for p in images}!={p.stem for p in gt.glob("*.png")}:raise ValueError("Expected 2000 paired ADE20K images/masks")
    if a.limit and a.limit>len(images):raise ValueError("limit exceeds dataset")
    images=images[:a.limit]
    proc=AutoImageProcessor.from_pretrained(P/"weights",local_files_only=True,use_fast=False)
    net,info=BeitForSemanticSegmentation.from_pretrained(P/"weights",local_files_only=True,output_loading_info=True,attn_implementation="eager")
    if any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")):raise RuntimeError(str(info))
    if net.config.num_labels!=150:raise ValueError("Expected 150 ADE20K classes")
    net.eval().to(a.device)
    masks=out/"masks";masks.mkdir()
    hist=np.zeros((150,150),dtype=np.int64)
    secs=0;start=time.perf_counter()
    update_status(out,phase="inference",total_images=len(images),completed_images=0)
    with torch.inference_mode(),(out/"predictions.jsonl").open("w") as log:
        for i,path in enumerate(images):
            with Image.open(path) as im:
                im=im.convert("RGB");size=(im.height,im.width)
                inputs=proc(images=im,return_tensors="pt").to(a.device)
            torch.musa.synchronize();t=time.perf_counter()
            logits=net(**inputs).logits
            torch.musa.synchronize();secs+=time.perf_counter()-t
            pred=proc.post_process_semantic_segmentation(SimpleNamespace(logits=logits),target_sizes=[size])[0].cpu().numpy().astype(np.uint8)
            with Image.open(gt/(path.stem+".png")) as g: label=np.asarray(g,dtype=np.int32)
            if label.shape!=pred.shape or label.max()>150:raise ValueError("Bad ADE20K mask")
            valid=(label>=1)&(label<=150)
            hist+=np.bincount((label[valid]-1)*150+pred[valid],minlength=22500).reshape(150,150)
            Image.fromarray(pred).save(masks/(path.stem+".png"))
            log.write(json.dumps(dict(image=path.name,prediction="masks/"+path.stem+".png",ground_truth=str(gt/(path.stem+".png"))))+"\n")
            if (i+1)%20==0 or i+1==len(images):
                print(f"Processed {i+1}/{len(images)}",flush=True)
                update_status(out,completed_images=i+1)
    elapsed=time.perf_counter()-start
    diag=np.diag(hist);union=hist.sum(0)+hist.sum(1)-diag
    iou=np.divide(diag,union,out=np.full(150,np.nan),where=union>0)
    per=[dict(id=i,name=net.config.id2label[i],iou=None if np.isnan(iou[i]) else float(iou[i])) for i in range(150)]
    summary=dict(model="microsoft/beit-large-finetuned-ade-640-640",dataset="ADE20K validation",
       images=len(images),full_images=2000,mean_iou=float(np.nanmean(iou)),pixel_accuracy=float(diag.sum()/hist.sum()),
       per_class_iou=per,ignore_label=0,ground_truth_mapping="ADE label 1..150 -> model IDs 0..149",
       postprocess="bilinear logits resize to original mask resolution then argmax",precision="float32",
       device=a.device,visible_gpu_count=1,musa_visible_devices=os.environ.get("MUSA_VISIBLE_DEVICES"),
       forward_seconds=secs,elapsed_seconds=elapsed,peak_allocated_gib=torch.musa.max_memory_allocated()/1024**3,
       scoring="model-local pixel confusion matrix; no public segmentation bundle",limitations="mIoU only over classes with nonzero union")
    np.save(out/"confusion_matrix.npy",hist)
    write_json(out/"summary.json",summary)
    print(json.dumps({k:v for k,v in summary.items() if k!="per_class_iou"},indent=2),flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",type=Path,default=ROOT/"dataset/ADE20K")
    parser.add_argument("--result-dir",type=Path,default=P/"result")
    parser.add_argument("--device",default="musa:0")
    parser.add_argument("--limit",type=int)
    a=parser.parse_args()
    if a.limit is not None and a.limit<1:parser.error("limit must be positive")
    root=resolve_result_dir(P,a.result_dir);root.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix="smoke_" if a.limit else "ade20k_validation_",dir=root))
    write_json(out/"run_record.json",dict(argv=sys.argv,python=sys.executable,pid=os.getpid(),started_at=timestamp()))
    update_status(out,state="running",phase="initializing",completed_images=0)
    with capture_output(out):
        print("Results:",out,flush=True)
        try:run(a,out)
        except KeyboardInterrupt:update_status(out,state="interrupted",exit_code=130);return 130
        except Exception as e:traceback.print_exc();update_status(out,state="failed",exit_code=1,error=str(e));return 1
        update_status(out,state="completed",phase="completed",exit_code=0,finished_at=timestamp())
    return 0
if __name__=="__main__":raise SystemExit(main())
