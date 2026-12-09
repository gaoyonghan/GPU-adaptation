"""Offline watermark classification on all fixed replacement-data Parquet rows."""
import argparse,io,sys,hashlib
from pathlib import Path
from time import perf_counter
from collections import Counter
sys.dont_write_bytecode=True
import torch
import pyarrow.parquet as pq
from PIL import Image
from transformers import AutoImageProcessor,AutoModelForImageClassification
from device_runtime import select_device,synchronize,device_name,execution_info
sys.path.insert(0,str(next(parent for parent in Path(__file__).resolve().parents if (parent / "evaluate.py").is_file())))
from output_format import read,write,require,file_hash,publish

def main():
 p=argparse.ArgumentParser()
 for n in ("model-dir","dataset","output"):p.add_argument("--"+n,type=Path,required=True)
 p.add_argument("--device",default="auto");p.add_argument("--batch-size",type=int,default=32);p.add_argument("--limit",type=int,default=0)
 a=p.parse_args();wall=perf_counter()
 binding=read(Path(__file__).with_name("dataset_binding.json"));expected=binding["expected_images"]
 require(a.batch_size>0 and 0<=a.limit<expected,"Invalid batch size/limit; 0 selects all data")
 require(not a.output.exists(),"Output already exists")
 labels={int(i):name for i,name in read(a.model_dir/"config.json")["id2label"].items()}
 require(labels=={int(i):n for i,n in binding["labels"].items()},"Model/dataset class mapping differs")
 for f in binding["files"]:
  require(file_hash(a.dataset/f["file"])==f["sha256"],"Source Parquet changed: "+f["file"])
  pf=pq.ParquetFile(a.dataset/f["file"])
  require(pf.metadata.num_rows==f["rows"] and set(pf.schema_arrow.names)=={"image","label"},"Source schema/row count mismatch")
 require(sum(f["rows"] for f in binding["files"])==expected,"Invalid binding")
 selected=set(i*expected//a.limit for i in range(a.limit)) if a.limit else None
 weights_hashes={n:file_hash(a.model_dir/n) for n in ("pytorch_model.bin","config.json","preprocessor_config.json")}
 device=select_device(a.device)
 if device.type=="mlu":
  torch.backends.mlu.matmul.allow_tf32=False;torch.backends.cnnl.allow_tf32=False
 else:
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 processor=AutoImageProcessor.from_pretrained(a.model_dir,local_files_only=True,use_fast=False)
 model,loading=AutoModelForImageClassification.from_pretrained(a.model_dir,local_files_only=True,output_loading_info=True)
 require(not any(loading.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")),"Checkpoint loading mismatch: "+str(loading))
 model=model.eval().to(device)
 predictions=[];samples=[];total=0.;timed=0;global_index=0;target=a.limit or expected
 with torch.inference_mode():
  for shard,f in enumerate(binding["files"]):
   local_index=0
   for record in pq.ParquetFile(a.dataset/f["file"]).iter_batches(batch_size=a.batch_size):
    batch=[];images=[]
    for row in record.to_pylist():
     take=selected is None or global_index in selected
     if take:
      require(row["label"] in labels and row["image"]["bytes"],"Invalid GT or missing image")
      sample=dict(sample_id=f"train/shard_{shard:05d}/{local_index:06d}",label=int(row["label"]),
       source_file=f["file"],row_index=local_index,global_index=global_index,
       image_sha256=hashlib.sha256(row["image"]["bytes"]).hexdigest(),source_image_path=row["image"].get("path"))
      with Image.open(io.BytesIO(row["image"]["bytes"])) as image:images.append(image.convert("RGB"))
      batch.append(sample)
     global_index+=1;local_index+=1
    if not batch:continue
    inputs=processor(images,return_tensors="pt").to(device)
    require(tuple(inputs["pixel_values"].shape[-2:])==(224,224),"Expected 224x224 input")
    synchronize(device);begin=perf_counter()
    logits=model(**inputs).logits
    synchronize(device);total+=perf_counter()-begin;timed+=len(batch)
    require(logits.device.type==device.type and logits.shape==(len(batch),2),"Unexpected device/output shape")
    require(bool(torch.isfinite(logits).all().item()),"Non-finite logits")
    scores,indices=logits.topk(2,dim=1)
    for row,ranking,values in zip(batch,indices.cpu().tolist(),scores.cpu().tolist()):
     predictions.append(dict(sample_id=row["sample_id"],prediction=ranking[0],topk=ranking,scores=values))
    samples.extend(batch)
    if len(predictions)==len(batch) or len(predictions)==target or len(predictions)//512!=(len(predictions)-len(batch))//512:
     print(f"Inference {len(predictions)}/{target}",flush=True)
   require(local_index==f["rows"],"Incomplete shard read")
 require(global_index==expected and timed==len(samples)==len(predictions)==target,"Incomplete coverage")
 counts=dict(Counter(str(r["label"]) for r in samples))
 if not a.limit:require(counts==binding["class_counts"],"GT class distribution differs")
 for f in binding["files"]:require(file_hash(a.dataset/f["file"])==f["sha256"],"Data changed during inference")
 for n,h in weights_hashes.items():require(file_hash(a.model_dir/n)==h,"Model file changed: "+n)
 phase="smoke" if a.limit else "full"
 annotation=dict(categories=[dict(id=i,name=labels[i]) for i in sorted(labels)],
  samples=[dict(sample_id=r["sample_id"],label=r["label"]) for r in samples])
 metadata=dict(model=dict(model_id="amrul-hzz/watermark_detector"),
  dataset=dict(id=binding["dataset_id"],source_split="train",split=binding["evaluation_split"],full_eval_images=expected),
  qualification="smoke_subset" if a.limit else "replacement_dataset_full_evaluation",
  limitations=binding["limitations"],
  selection=dict(phase=phase,selected_images=len(samples),expected_images=len(samples)),
  conversion=dict(ranking="native_saved_order",score_type="logits"),
  source=dict(frozen_dataset=binding,ground_truth=dict(kind="replacement_dataset_original_labels",source_files=binding["files"]),model_files=weights_hashes),
  preprocessing=processor.to_dict(),
  native_execution=[dict(device=str(device),device_name=device_name(device),torch=torch.__version__,dtype=str(next(model.parameters()).dtype),**execution_info(device))])
 publish(a.output,annotation,predictions,metadata)
 write(a.output/"dataset_manifest.json",dict(binding=binding,class_counts=counts,samples=samples))
 timing=dict(definition="synchronized forward total / actual timed images * 1000; excludes preprocessing, H2D, D2H and scoring; includes first forward",
  phase=phase,batch_size=a.batch_size,dtype="torch.float32",device=device_name(device),forward_seconds=total,
  timed_images=timed,mean_forward_ms_per_image=total/timed*1000,inference_pipeline_wall_seconds=perf_counter()-wall)
 write(a.output/"forward_timing.json",timing);print(timing,flush=True)
if __name__=="__main__":main()
