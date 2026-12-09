from pathlib import Path
from collections import Counter
from time import perf_counter
import hashlib,io,json
import pyarrow as pa
from PIL import Image
import torch
from torch.utils.data import Dataset

class UTKDataset(Dataset):
    def __init__(self,root,split,processor,id2label,limit):
        self.root=root.expanduser().resolve(strict=True)
        self.image_dir=self.root
        self.split="train (evaluation use; training overlap unverified)"
        self.revision="local snapshot; see data_spec.json"
        self.processor=processor
        spec=json.loads(Path(__file__).with_name("data_spec.json").read_text())
        self.label_path=self.root/spec["file"]
        h=hashlib.sha256()
        with self.label_path.open("rb") as f:
            for b in iter(lambda:f.read(4*1024**2),b""):h.update(b)
        self.manifest_sha256=h.hexdigest()
        if self.manifest_sha256!=spec["sha256"]:raise ValueError("UTKFace source checksum mismatch")
        if id2label!={0:"Male",1:"Female"}:raise ValueError("Unexpected gender mapping")
        with pa.memory_map(str(self.label_path),"r") as f:
            table=pa.ipc.open_stream(f).read_all()
            rows=table.to_pylist()
        if len(rows)!=23704 or Counter(r["gender"] for r in rows)!={0:12390,1:11314}:
            raise ValueError("Unexpected source rows or genders")
        if any(r["age"] is None or not 0<=r["age"]<=120 for r in rows):raise ValueError("Invalid source age")
        self.manifest_count=len(rows)
        if limit is not None and limit>len(rows):raise ValueError("--limit exceeds data")
        chosen=list(enumerate(rows))[:limit]
        self.samples=[(f"utkface/{i:06d}",r["gender"]) for i,r in chosen]
        self.images=[r["image"]["bytes"] for i,r in chosen]
        self.age_by_id={f"utkface/{i:06d}":r["age"] for i,r in chosen}
    def __len__(self):return len(self.samples)
    def __getitem__(self,i):
        name,target=self.samples[i]
        with Image.open(io.BytesIO(self.images[i])) as im:
            pixels=self.processor(images=im.convert("RGB"),return_tensors="pt")["pixel_values"][0]
        if tuple(pixels.shape)!=(3,224,224) or not pixels.isfinite().all():raise ValueError("Invalid preprocessed input")
        return pixels,target,name

@torch.inference_mode()
def evaluate(model,loader,device,dtype,warmup,output,progress):
    processed=correct1=0
    forward_seconds=0.
    start=perf_counter()
    for batch,(pixels,targets,names) in enumerate(loader):
        pixels=pixels.to(device=device,dtype=dtype)
        if batch==0:
            for _ in range(warmup):model(pixel_values=pixels)
        torch.musa.synchronize(device)
        t=perf_counter()
        native=model(pixel_values=pixels)
        torch.musa.synchronize(device)
        forward_seconds+=perf_counter()-t
        raw=native.age_raw.float().cpu()
        probs=native.female_probability.float().cpu()
        if not torch.isfinite(raw).all() or not torch.isfinite(probs).all() or (probs<0).any() or (probs>1).any():
            raise ValueError("Invalid raw age or female probability")
        for name,target,age,pfemale in zip(names,targets.tolist(),raw.tolist(),probs.tolist()):
            # Preserve published >=0.5 female decision, including ties.
            ids=[1,0] if pfemale>=.5 else [0,1]
            values=[1-pfemale,pfemale]
            correct1+=ids[0]==target
            output.write(json.dumps({"image":name,"ground_truth_id":target,
                "age_raw":age,"age_reported":max(0,min(100,int(round(age)))),
                "gender_probability_female":pfemale,
                "top2":[{"id":idx,"label":model.config.id2label[idx],"score":values[idx]} for idx in ids]},
                allow_nan=False)+"\n")
        processed+=len(names)
        if processed%256<len(names) or processed==len(loader.dataset):
            output.flush();progress(processed);print(f"Processed {processed}/{len(loader.dataset)}",flush=True)
    if processed!=len(loader.dataset):raise RuntimeError("Incomplete inference")
    return {"images":processed,"top1_correct":correct1,"forward_seconds":forward_seconds,"elapsed_seconds":perf_counter()-start}
