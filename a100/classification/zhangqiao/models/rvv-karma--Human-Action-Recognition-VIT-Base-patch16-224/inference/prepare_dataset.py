"""Export encoded Parquet images and freeze one stratified 80/20 comparison split."""
import sys
sys.dont_write_bytecode=True
import argparse,json,hashlib,tempfile,shutil,io
from pathlib import Path
from collections import Counter
import pyarrow.parquet as pq
from PIL import Image
from sklearn.model_selection import train_test_split

DATA_LABELS=["calling","clapping","cycling","dancing","drinking","eating","fighting","hugging","laughing","listening_to_music","running","sitting","sleeping","texting","using_laptop"]
MODEL_LABELS=["Calling","Clapping","Cycling","Dancing","Drinking","Eating","Fighting","Hugging","Laughing","Listening Music","Running","Sitting","Sleeping","Texting","Using Laptop"]
def digest(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as stream:
  for chunk in iter(lambda:stream.read(1024*1024),b""):h.update(chunk)
 return h.hexdigest()
def write(path,value):
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
def main():
 p=argparse.ArgumentParser();p.add_argument("--dataset",type=Path,required=True);a=p.parse_args()
 root=a.dataset;src=root/"data/train-00000-of-00001.parquet"
 checksum=digest(src);out=root/"prepared"
 if out.exists():
  saved=json.loads((out/"fingerprints.json").read_text())
  assert saved["source_sha256"]==checksum,"Source Parquet changed"
  for name,sha in saved["artifacts_sha256"].items():assert digest(out/name)==sha,"Frozen split changed: "+name
  manifest=json.loads((out/"dataset_manifest.json").read_text())
  for row in manifest["samples"]:
   path=(out/row["image_path"]).resolve()
   assert path.is_relative_to(out.resolve()) and digest(path)==row["sha256"],"Exported image changed"
  print("Existing frozen dataset retained; all 12600 image hashes verified");return
 table=pq.read_table(src)
 assert table.num_rows==12600
 features=next(iter(json.loads((root/"dataset_infos.json").read_text()).values()))["features"]
 assert features["labels"]["names"]==DATA_LABELS
 rows=table.to_pylist()
 labels=[int(row["labels"]) for row in rows]
 assert set(labels)==set(range(15))
 train_ids,eval_ids=train_test_split(list(range(len(rows))),test_size=0.2,random_state=42,stratify=labels)
 assert len(train_ids)==10080 and len(eval_ids)==2520 and not set(train_ids)&set(eval_ids)
 temp=Path(tempfile.mkdtemp(prefix=".prepare-",dir=root))
 try:
  samples=[]
  for i,row in enumerate(rows):
   raw=row["image"]["bytes"];assert raw
   with Image.open(io.BytesIO(raw)) as image:
    fmt=image.format;image.verify()
   extension={"JPEG":".jpg","PNG":".png","WEBP":".webp"}.get(fmt)
   assert extension,"Unknown image format "+str(fmt)
   rel=f"images/{i:08d}{extension}";path=temp/rel;path.parent.mkdir(exist_ok=True)
   path.write_bytes(raw)
   samples.append(dict(sample_id=f"train:{i:08d}",source_row=i,source_image_path=row["image"].get("path"),
                       image_path=rel,label=labels[i],sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw)))
  manifest=dict(schema="human-action-fixed-dataset/v1",source="Bingsu/Human_Action_Recognition",source_split="train",
                source_file="data/train-00000-of-00001.parquet",source_sha256=checksum,dataset_infos_sha256=digest(root/"dataset_infos.json"),
                label_mapping=[dict(id=i,dataset_name=d,model_name=m) for i,(d,m) in enumerate(zip(DATA_LABELS,MODEL_LABELS))],
                samples=samples)
  write(temp/"dataset_manifest.json",manifest)
  for name,indices in [("train",train_ids),("eval",eval_ids)]:
   write(temp/f"splits/{name}.json",dict(schema="human-action-fixed-split/v1",split=name,seed=42,stratified=True,test_size=0.2,
        source_sha256=checksum,sample_ids=[samples[i]["sample_id"] for i in sorted(indices)],
        class_counts=dict(sorted(Counter(labels[i] for i in indices).items()))))
  write(temp/"fingerprints.json",dict(source_sha256=checksum,artifacts_sha256={n:digest(temp/n) for n in ["dataset_manifest.json","splits/train.json","splits/eval.json"]},
        purpose="Fixed MLU590/A100 comparison subset; not the author's original held-out partition; training overlap unverified."))
  assert digest(src)==checksum
  temp.rename(out)
  print("Exported",len(samples),"images; train=10080 eval=2520; seed=42; stratified",flush=True)
 finally:
  if temp.exists():shutil.rmtree(temp)
if __name__=="__main__":main()
