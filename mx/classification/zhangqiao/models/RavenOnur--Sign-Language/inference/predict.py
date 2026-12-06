"""Classify the fixed Sign Language MNIST test CSV with explicit letter mapping."""
import sys
sys.dont_write_bytecode=True
import argparse,csv,hashlib
from pathlib import Path
from time import perf_counter
from collections import Counter
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor,AutoModelForImageClassification
from device_runtime import select_device,synchronize,device_name,execution_info
sys.path.insert(0,str(next(parent for parent in Path(__file__).resolve().parents if (parent / "evaluate.py").is_file())))
from output_format import read,write,require,file_hash,publish

def load_test(dataset,labels):
 binding=read(Path(__file__).with_name("dataset_binding.json"))
 path=dataset/binding["file"]
 require(file_hash(path)==binding["sha256"],"Test CSV differs from frozen hardware-comparison input")
 require([labels[i] for i in range(24)]==list("ABCDEFGHIKLMNOPQRSTUVWXY"),"Unexpected model letter order")
 rows=[]
 with path.open(newline="") as f:
  reader=csv.reader(f)
  require(next(reader)==["label"]+[f"pixel{i}" for i in range(1,785)],"Unexpected CSV columns")
  for i,row in enumerate(reader):
   require(len(row)==785,"Invalid CSV row length")
   source_label=int(row[0]);entry=binding["mapping"].get(str(source_label))
   require(entry is not None and labels[entry["model_id"]]==entry["letter"]==chr(65+source_label),"Unmapped or incorrect letter label")
   values=[int(v) for v in row[1:]]
   require(all(0<=v<=255 for v in values),"Pixel outside [0,255]")
   pixels=np.asarray(values,dtype=np.uint8).reshape(28,28)
   rows.append(dict(sample_id=f"test:{i:08d}",source_row=i,dataset_label=source_label,letter=entry["letter"],
                    label=entry["model_id"],pixels=pixels,pixel_sha256=hashlib.sha256(pixels.tobytes()).hexdigest()))
 require(len(rows)==binding["images"]==7172,"Unexpected test coverage")
 require(dict(Counter(str(r["dataset_label"]) for r in rows))==binding["dataset_label_counts"],"GT label counts changed")
 return rows,binding

def main():
 p=argparse.ArgumentParser()
 for n in ["model-dir","dataset","output"]:p.add_argument("--"+n,type=Path,required=True)
 p.add_argument("--device",default="auto");p.add_argument("--batch-size",type=int,default=32);p.add_argument("--limit",type=int,default=0)
 a=p.parse_args()
 require(a.batch_size>0 and 0<=a.limit<7172,"Invalid batch/limit; use 0 for all 7172 test samples")
 require(not a.output.exists(),"Output exists")
 labels={int(i):v for i,v in read(a.model_dir/"config.json")["id2label"].items()}
 require(set(labels)==set(range(24)),"Expected full 24-class model")
 samples,binding=load_test(a.dataset,labels)
 if a.limit:samples=[samples[i*len(samples)//a.limit] for i in range(a.limit)]
 device=select_device(a.device)
 if device.type=="mlu":
  torch.backends.mlu.matmul.allow_tf32=False;torch.backends.cnnl.allow_tf32=False
 else:
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 processor=AutoImageProcessor.from_pretrained(a.model_dir,local_files_only=True,use_fast=False)
 model,info=AutoModelForImageClassification.from_pretrained(a.model_dir,local_files_only=True,output_loading_info=True)
 require(not any(info.get(k) for k in ["missing_keys","unexpected_keys","mismatched_keys","error_msgs"]),"Checkpoint loading mismatch: "+str(info))
 model=model.eval().to(device)
 predictions=[];total=0.;timed=0
 with torch.inference_mode():
  for start in range(0,len(samples),a.batch_size):
   batch=samples[start:start+a.batch_size]
   images=[Image.fromarray(r["pixels"]).convert("RGB") for r in batch]
   inputs=processor(images,return_tensors="pt").to(device)
   require(tuple(inputs["pixel_values"].shape[-2:])==(224,224),"Unexpected preprocessing shape")
   synchronize(device);begin=perf_counter()
   logits=model(**inputs).logits
   synchronize(device);total+=perf_counter()-begin;timed+=len(batch)
   require(logits.device.type==device.type and logits.shape==(len(batch),24),"Unexpected output device/shape")
   values,indices=logits.topk(5,dim=1)
   for row,ranking,scores in zip(batch,indices.cpu().tolist(),values.cpu().tolist()):
    predictions.append(dict(sample_id=row["sample_id"],prediction=ranking[0],topk=ranking,scores=scores))
   if start==0 or len(predictions)==len(samples) or start//a.batch_size%50==0:print(f"Inference {len(predictions)}/{len(samples)}",flush=True)
 require(timed==len(predictions)==len(samples),"Incomplete inference")
 require(file_hash(a.dataset/binding["file"])==binding["sha256"],"Test CSV changed during inference")
 phase="smoke" if a.limit else "full"
 annotation=dict(categories=[dict(id=i,name=labels[i]) for i in range(24)],samples=[dict(sample_id=r["sample_id"],label=r["label"]) for r in samples])
 metadata=dict(model=dict(model_id="RavenOnur/Sign-Language"),dataset=dict(id="datamunge/sign-language-mnist",split="test",source_file=binding["file"]),
   qualification="smoke_subset" if a.limit else "alternative_dataset_test_split",
   limitations=["The author's original training/test dataset is undisclosed. This is evaluation on an alternative labeled dataset; training overlap is unverified and the author's reported 100% is not a comparable baseline."],
   selection=dict(phase=phase,selected_images=len(samples),expected_images=len(samples)),
   conversion=dict(ranking="native_saved_order",score_type="logits",label_mapping="source alphabet index -> letter -> model ID"),
   source=dict(ground_truth=dict(kind="test_csv_label_column",sha256=binding["sha256"]),dataset_binding=binding,
               model_files={n:file_hash(a.model_dir/n) for n in ["config.json","preprocessor_config.json","model.safetensors"]}),
   preprocessing=dict(source_pixels="28x28 uint8 grayscale in CSV row-major order; replicated to RGB",processor=processor.to_dict()),
   native_execution=[dict(device=str(device),device_name=device_name(device),torch=torch.__version__,dtype=str(next(model.parameters()).dtype),**execution_info(device))])
 publish(a.output,annotation,predictions,metadata)
 write(a.output/"dataset_manifest.json",dict(binding=binding,samples=[{k:v for k,v in row.items() if k!="pixels"} for row in samples]))
 timing=dict(definition="synchronized forward total / actual timed images * 1000; excludes CSV parsing, preprocessing, H2D, D2H and scoring; includes first forward",phase=phase,batch_size=a.batch_size,dtype="torch.float32",device=device_name(device),forward_seconds=total,timed_images=timed,mean_forward_ms_per_image=total/timed*1000)
 write(a.output/"forward_timing.json",timing);print(timing,flush=True)
if __name__=="__main__":main()
