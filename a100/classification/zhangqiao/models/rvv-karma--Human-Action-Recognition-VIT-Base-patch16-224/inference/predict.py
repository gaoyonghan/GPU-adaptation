"""Run ViT classification on the frozen cross-hardware evaluation split."""
import sys
sys.dont_write_bytecode=True
import argparse
from pathlib import Path
from time import perf_counter
from collections import Counter
import torch
from PIL import Image
from transformers import AutoImageProcessor,AutoModelForImageClassification
from device_runtime import select_device,synchronize,device_name,execution_info
sys.path.insert(0,str(next(parent for parent in Path(__file__).resolve().parents if (parent / "evaluate.py").is_file())))
from output_format import read,write,require,file_hash,publish

def fixed_samples(dataset,model_labels):
 prepared=dataset/"prepared"
 binding=read(Path(__file__).with_name("dataset_binding.json"))
 fp=read(prepared/"fingerprints.json")
 require(fp==binding,"Dataset fingerprint differs from the fixed model binding; copy the same prepared/ directory")
 for name,sha in binding["artifacts_sha256"].items():
  require(file_hash(prepared/name)==sha,"Frozen manifest/split hash mismatch: "+name)
 manifest=read(prepared/"dataset_manifest.json")
 require(manifest["source_sha256"]==binding["source_sha256"],"Source fingerprint differs")
 mapping=manifest["label_mapping"]
 require({r["id"]:r["model_name"] for r in mapping}==model_labels,"Dataset-to-model label mapping differs")
 require(len(manifest["samples"])==12600,"Expected complete source manifest")
 lookup={r["sample_id"]:r for r in manifest["samples"]}
 require(len(lookup)==12600,"Duplicate source sample IDs")
 train=read(prepared/"splits/train.json");evaluation=read(prepared/"splits/eval.json")
 train_ids=train["sample_ids"];eval_ids=evaluation["sample_ids"]
 require(len(set(train_ids))==len(train_ids)==10080 and len(set(eval_ids))==len(eval_ids)==2520,"Invalid partition size/duplicates")
 require(not set(train_ids)&set(eval_ids) and set(train_ids)|set(eval_ids)==set(lookup),"Frozen train/eval partition is incomplete or overlaps")
 rows=[lookup[sid] for sid in eval_ids]
 require(dict(sorted(Counter(str(r["label"]) for r in rows).items()))==evaluation["class_counts"],"GT distribution mismatch")
 source=dataset/manifest["source_file"]
 if source.exists():require(file_hash(source)==manifest["source_sha256"],"Original Parquet changed")
 for row in rows:
  path=(prepared/row["image_path"]).resolve()
  require(path.is_relative_to(prepared.resolve()),"Image outside prepared directory")
  require(path.stat().st_size==row["bytes"] and file_hash(path)==row["sha256"],"Image hash mismatch: "+row["sample_id"])
 return rows,binding

def main():
 p=argparse.ArgumentParser()
 for n in ["model-dir","dataset","output"]:p.add_argument("--"+n,type=Path,required=True)
 p.add_argument("--device",default="auto");p.add_argument("--batch-size",type=int,default=32);p.add_argument("--limit",type=int,default=0)
 a=p.parse_args()
 require(a.batch_size>0 and 0<=a.limit<2520,"Invalid batch size/limit; 0 selects all 2520 eval samples")
 require(not a.output.exists(),"Output already exists")
 labels={int(i):name for i,name in read(a.model_dir/"config.json")["id2label"].items()}
 require(set(labels)==set(range(15)),"Expected 15 model outputs")
 samples,binding=fixed_samples(a.dataset,labels)
 if a.limit:samples=[samples[i*len(samples)//a.limit] for i in range(a.limit)]
 before={r["sample_id"]:((a.dataset/"prepared"/r["image_path"]).stat().st_size,(a.dataset/"prepared"/r["image_path"]).stat().st_mtime_ns) for r in samples}
 device=select_device(a.device)
 if device.type=="mlu":
  torch.backends.mlu.matmul.allow_tf32=False
  torch.backends.cnnl.allow_tf32=False
 else:
  torch.backends.cuda.matmul.allow_tf32=False
  torch.backends.cudnn.allow_tf32=False
 processor=AutoImageProcessor.from_pretrained(a.model_dir,local_files_only=True,use_fast=False)
 model,loading=AutoModelForImageClassification.from_pretrained(a.model_dir,local_files_only=True,output_loading_info=True)
 require(not any(loading.get(k) for k in ["missing_keys","unexpected_keys","mismatched_keys","error_msgs"]),"Checkpoint loading mismatch: "+str(loading))
 model=model.eval().to(device)
 predictions=[];total=0.;timed=0
 with torch.inference_mode():
  for start in range(0,len(samples),a.batch_size):
   batch=samples[start:start+a.batch_size];images=[]
   for row in batch:
    with Image.open(a.dataset/"prepared"/row["image_path"]) as image:images.append(image.convert("RGB"))
   inputs=processor(images,return_tensors="pt").to(device)
   require(tuple(inputs["pixel_values"].shape[-2:])==(224,224),"Expected 224x224")
   synchronize(device);begin=perf_counter()
   logits=model(**inputs).logits
   synchronize(device);total+=perf_counter()-begin;timed+=len(batch)
   require(logits.device.type==device.type and logits.shape==(len(batch),15),"Unexpected output shape/device")
   scores,indices=logits.topk(5,dim=1)
   for row,ranking,values in zip(batch,indices.cpu().tolist(),scores.cpu().tolist()):
    predictions.append(dict(sample_id=row["sample_id"],prediction=ranking[0],topk=ranking,scores=values))
   if start==0 or len(predictions)==len(samples) or start//a.batch_size%50==0:print(f"Inference {len(predictions)}/{len(samples)}",flush=True)
 require(timed==len(predictions)==len(samples),"Incomplete coverage")
 for row in samples:
  path=a.dataset/"prepared"/row["image_path"];st=path.stat()
  require(before[row["sample_id"]]==(st.st_size,st.st_mtime_ns) and file_hash(path)==row["sha256"],"Image changed during inference")
 require(read(a.dataset/"prepared/fingerprints.json")==binding,"Dataset fingerprint changed during inference")
 for name,sha in binding["artifacts_sha256"].items():require(file_hash(a.dataset/"prepared"/name)==sha,"Frozen split changed during inference")
 phase="smoke" if a.limit else "full"
 annotation=dict(categories=[dict(id=i,name=labels[i]) for i in sorted(labels)],samples=[dict(sample_id=r["sample_id"],label=r["label"]) for r in samples])
 metadata=dict(model=dict(model_id="rvv-karma/Human-Action-Recognition-VIT-Base-patch16-224"),
  dataset=dict(id="Bingsu/Human_Action_Recognition",source_split="train",split="fixed_stratified_20_percent_comparison",seed=42,full_eval_images=2520),
  qualification="smoke_subset" if a.limit else "fixed_hardware_comparison_subset",
  limitations=["This split is not the author's original validation membership; overlap with the author's training data is unverified. Accuracy is for hardware comparison, not an independent generalization estimate."],
  selection=dict(phase=phase,selected_images=len(samples),expected_images=len(samples)),
  conversion=dict(ranking="native_saved_order",score_type="logits"),
  source=dict(frozen_dataset=binding,ground_truth=dict(kind="frozen_source_labels",split_sha256=binding["artifacts_sha256"]["splits/eval.json"]),
              model_files={n:file_hash(a.model_dir/n) for n in ["model.safetensors","config.json","preprocessor_config.json"]}),
  preprocessing=processor.to_dict(),
  native_execution=[dict(device=str(device),device_name=device_name(device),torch=torch.__version__,dtype=str(next(model.parameters()).dtype),**execution_info(device))])
 publish(a.output,annotation,predictions,metadata)
 write(a.output/"dataset_manifest.json",dict(binding=binding,samples=samples))
 timing=dict(definition="synchronized forward total / actual timed images * 1000; excludes preprocessing, H2D, D2H and scoring; includes first forward",phase=phase,
             batch_size=a.batch_size,dtype="torch.float32",device=device_name(device),forward_seconds=total,timed_images=timed,mean_forward_ms_per_image=total/timed*1000)
 write(a.output/"forward_timing.json",timing);print(timing,flush=True)
if __name__=="__main__":main()
