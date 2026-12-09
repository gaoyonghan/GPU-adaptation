import hashlib,io,json
from pathlib import Path
from itertools import zip_longest
from PIL import Image
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset
QUALIFICATION="FairFace validation gender annotations: Male=0 to man=0, Female=1 to woman=1. Measures agreement with dataset binary annotations; training overlap unknown. Root parquet only; identical 0.25 copy excluded. Top-5 not applicable."

class FairFaceDataset(Dataset):
    def __init__(self,root,split,processor,id2label,limit):
        if id2label!={0:"man",1:"woman"}:raise ValueError("Unexpected model labels")
        self.root=Path(root).expanduser().resolve(strict=True)
        self.image_dir=self.root;self.split=split;self.revision="local_sha256_snapshot"
        self.processor=processor
        snap=json.loads((Path(__file__).parent/"dataset_snapshot.json").read_text())
        f=self.root/snap["file"]
        if f.stat().st_size!=snap["size"] or hashlib.sha256(f.read_bytes()).hexdigest()!=snap["sha256"]:
            raise ValueError("FairFace SHA256 mismatch")
        q=pq.ParquetFile(f)
        meta=json.loads(q.schema_arrow.metadata[b"huggingface"])
        if meta["info"]["features"]["gender"]["names"]!=["Male","Female"]:raise ValueError("Source labels changed")
        table=q.read(columns=["image","gender"])
        labels=table.column("gender").to_pylist()
        if len(labels)!=10954 or labels.count(0)!=5792 or labels.count(1)!=5162:raise ValueError("Source counts changed")
        self.manifest_count=len(labels)
        if limit is not None and limit>len(labels):raise ValueError("--limit too large")
        groups=[[i for i,y in enumerate(labels) if y==c] for c in (0,1)]
        ids=[i for pair in zip_longest(*groups) for i in pair if i is not None][:limit]
        self.samples=[(f"validation/row-{i:06d}",labels[i]) for i in ids]
        self.images=[table.column("image")[i].as_py()["bytes"] for i in ids]
        if not all(self.images):raise ValueError("Missing embedded images")
        manifest=dict(dataset="FairFace",split=split,qualification=QUALIFICATION,source_file=snap,
             label_mapping={"0":"man","1":"woman"},available_images=10954,
             samples=[dict(sample_id=n,label=y,source_row=i) for (n,y),i in zip(self.samples,ids)])
        self.manifest_text=json.dumps(manifest,sort_keys=True,indent=2)+"\n"
        self.manifest_sha256=hashlib.sha256(self.manifest_text.encode()).hexdigest();self.label_path=None
    def save_manifest(self,run_dir):
        self.label_path=Path(run_dir)/"ground_truth_manifest.json"
        self.label_path.write_text(self.manifest_text)
    def __len__(self):return len(self.samples)
    def __getitem__(self,i):
        n,y=self.samples[i]
        with Image.open(io.BytesIO(self.images[i])) as im:
            pixels=self.processor(images=im.convert("RGB"),return_tensors="pt")["pixel_values"][0]
        if tuple(pixels.shape)!=(3,224,224) or not pixels.isfinite().all():raise ValueError("Invalid preprocessing")
        return pixels,y,n

from time import perf_counter

@torch.inference_mode()
def evaluate(model, loader, device, dtype, warmup, output, progress):
    samples = len(loader.dataset)
    processed = correct1 = correct5 = 0
    forward_seconds = 0.0
    next_report = 256
    started = perf_counter()
    for batch_index, (pixels, targets, names) in enumerate(loader):
        pixels = pixels.to(device=device, dtype=dtype)
        if batch_index == 0:
            for _ in range(warmup):
                model(pixel_values=pixels).logits
        torch.musa.synchronize(device)
        forward_start = perf_counter()
        logits = model(pixel_values=pixels).logits
        torch.musa.synchronize(device)
        forward_seconds += perf_counter() - forward_start
        logits = logits.float().cpu()
        if logits.shape != (len(names), 2) or not logits.isfinite().all().item():
            raise RuntimeError(f"Expected finite (batch, 2) native logits after {processed} images.")
        scores, indices = logits.softmax(dim=1).topk(2, dim=1)
        for name, target, ids, values in zip(names, targets.tolist(), indices.tolist(), scores.tolist()):
            correct1 += ids[0] == target
            correct5 += target in ids
            output.write(json.dumps({
                "image": name,
                "ground_truth_id": target,
                "top2": [{"id": idx, "label": model.config.id2label[idx], "score": score}
                         for idx, score in zip(ids, values)],
            }, ensure_ascii=False, allow_nan=False) + "\n")
        processed += len(names)
        if processed >= next_report or processed == samples:
            elapsed = perf_counter() - started
            print(f"Processed {processed:,}/{samples:,} images ({processed / elapsed:.1f} img/s).",
                  flush=True)
            output.flush()
            progress(processed)
            next_report = (processed // 256 + 1) * 256
    if processed != samples:
        raise RuntimeError(f"Evaluated {processed} / {samples} images.")
    return {
        "images": processed,
        "top1_correct": correct1,
        "top5_correct": correct5,
        "forward_seconds": forward_seconds,
        "elapsed_seconds": perf_counter() - started,
    }
