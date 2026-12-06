"""Offline SmokeFire test inference. CUDA and MLU share data, preprocessing and output schema."""
import argparse,io,sys
from pathlib import Path
from time import perf_counter
from collections import Counter
sys.dont_write_bytecode=True
import torch
import pyarrow.parquet as pq
from PIL import Image
from transformers import AutoImageProcessor,AutoModelForImageClassification
from device_runtime import select_device,synchronize,device_name,execution_info
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from output_format import read,write,require,file_hash,publish

def main():
 p=argparse.ArgumentParser()
 for n in ("model-dir","dataset","output"):p.add_argument("--"+n,type=Path,required=True)
 p.add_argument("--device",default="auto");p.add_argument("--batch-size",type=int,default=32);p.add_argument("--limit",type=int,default=0)
 a=p.parse_args()
 binding=read(Path(__file__).with_name("dataset_binding.json"))
 expected=binding["expected_images"]
 require(a.batch_size>0 and 0<=a.limit<expected,"Invalid batch size/limit; 0 selects all test images")
 require(not a.output.exists(),"Output already exists")
 labels={int(i):name for i,name in read(a.model_dir/"config.json")["id2label"].items()}
 require(labels=={int(i):n for i,n in binding["labels"].items()},"Model/dataset class mapping differs")
 source=a.dataset/binding["source_file"]
 require(file_hash(source)==binding["source_sha256"],"Test Parquet differs from the fixed binding; copy the identical file to A100")
 table=pq.read_table(source)
 require(table.num_rows==expected and set(table.column_names)=={"image","label"},"Unexpected test schema/count")
 native=table.to_pylist()
 samples=[]
 for i,row in enumerate(native):
  require(row["label"] in labels and row["image"]["bytes"],"Invalid GT or missing embedded image")
  import hashlib
  samples.append(dict(sample_id=f"test/{i:06d}",label=int(row["label"]),row_index=i,
    image_sha256=hashlib.sha256(row["image"]["bytes"]).hexdigest(),source_image_path=row["image"].get("path")))
 if a.limit:samples=[samples[i*len(samples)//a.limit] for i in range(a.limit)]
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
 predictions=[];total=0.;timed=0
 with torch.inference_mode():
  for start in range(0,len(samples),a.batch_size):
   batch=samples[start:start+a.batch_size];images=[]
   for row in batch:
    with Image.open(io.BytesIO(native[row["row_index"]]["image"]["bytes"])) as image:images.append(image.convert("RGB"))
   inputs=processor(images,return_tensors="pt").to(device)
   require(tuple(inputs["pixel_values"].shape[-2:])==(224,224),"Expected 224x224 input")
   synchronize(device);begin=perf_counter()
   logits=model(**inputs).logits
   synchronize(device);total+=perf_counter()-begin;timed+=len(batch)
   require(logits.device.type==device.type and logits.shape==(len(batch),3),"Unexpected output device/shape")
   require(bool(torch.isfinite(logits).all().item()),"Non-finite model output")
   scores,indices=logits.topk(3,dim=1)
   for row,ranking,values in zip(batch,indices.cpu().tolist(),scores.cpu().tolist()):
    predictions.append(dict(sample_id=row["sample_id"],prediction=ranking[0],topk=ranking,scores=values))
   print(f"Inference {len(predictions)}/{len(samples)}",flush=True)
 require(timed==len(samples)==len(predictions),"Incomplete test coverage")
 require(file_hash(source)==binding["source_sha256"],"Test data changed during inference")
 for n,h in weights_hashes.items():require(file_hash(a.model_dir/n)==h,"Model file changed: "+n)
 phase="smoke" if a.limit else "full"
 annotation=dict(categories=[dict(id=i,name=labels[i]) for i in sorted(labels)],
                 samples=[dict(sample_id=r["sample_id"],label=r["label"]) for r in samples])
 metadata=dict(model=dict(model_id="EdBianchi/vit-fire-detection"),
  dataset=dict(id="EdBianchi/SmokeFire",source_split="test",split="test",full_eval_images=expected),
  qualification="smoke_subset" if a.limit else "official_test_split",
  selection=dict(phase=phase,selected_images=len(samples),expected_images=len(samples)),
  conversion=dict(ranking="native_saved_order",score_type="logits"),
  source=dict(frozen_dataset=binding,ground_truth=dict(kind="official_test_parquet_labels",source_sha256=binding["source_sha256"]),model_files=weights_hashes),
  preprocessing=processor.to_dict(),native_execution=[dict(device=str(device),device_name=device_name(device),torch=torch.__version__,dtype=str(next(model.parameters()).dtype),**execution_info(device))])
 publish(a.output,annotation,predictions,metadata)
 write(a.output/"dataset_manifest.json",dict(binding=binding,class_counts=dict(Counter(str(r["label"]) for r in samples)),samples=samples))
 timing=dict(definition="synchronized forward total / actual timed images * 1000; excludes preprocessing, H2D, D2H and scoring; includes first forward",
  phase=phase,batch_size=a.batch_size,dtype="torch.float32",device=device_name(device),forward_seconds=total,timed_images=timed,mean_forward_ms_per_image=total/timed*1000)
 write(a.output/"forward_timing.json",timing);print(timing,flush=True)
if __name__=="__main__":main()
