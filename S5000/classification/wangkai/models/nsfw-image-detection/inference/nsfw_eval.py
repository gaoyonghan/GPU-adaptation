import hashlib,io,json
from collections import Counter,OrderedDict
from itertools import zip_longest
from pathlib import Path
from PIL import Image
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

SOURCE_LABELS=["anime drawing","hentai","neutral","porn","sexy"]
LABEL_MAPPING={2:2,3:1}
EXPECTED_MODEL_LABELS={0:"gore_bloodshed_violent",1:"nudity_pornography",2:"safe_normal"}
QUALIFICATION=("Local porn+neutral subset only, not an official held-out test split. "
               "Source porn=3 maps to model nudity_pornography=1; neutral=2 maps to safe_normal=2. "
               "Original three-class outputs preserved: gore predictions count as errors. "
               "No gore ground truth; its recall cannot be evaluated. Anime drawing, hentai and sexy excluded. "
               "Top-5 not applicable; public macro metrics use ground-truth-observed labels.")

class NsfwDataset(Dataset):
    def __init__(self,root,split,processor,id2label,limit):
        if id2label!=EXPECTED_MODEL_LABELS: raise ValueError("Unexpected model label mapping")
        self.root=Path(root).expanduser().resolve(strict=True)
        self.image_dir=self.root
        self.split=split
        self.revision="local_sha256_snapshot"
        self.processor=processor
        self.cache=OrderedDict()
        snapshot=json.loads((Path(__file__).parent/"dataset_snapshot.json").read_text())
        if {f.name for f in self.root.glob("*.parquet")}!=set(snapshot):
            raise ValueError("Dataset shard set changed")
        self.snapshot=snapshot
        groups={1:[],2:[]}
        source_counts=Counter()
        for name,expected in sorted(snapshot.items()):
            f=self.root/name
            h=hashlib.sha256()
            with f.open("rb") as stream:
                for block in iter(lambda:stream.read(8*1024**2),b""):h.update(block)
            if f.stat().st_size!=expected["size"] or h.hexdigest()!=expected["sha256"]:
                raise ValueError("Dataset SHA256 mismatch: "+name)
            q=pq.ParquetFile(f)
            meta=json.loads(q.schema_arrow.metadata[b"huggingface"])
            if meta["info"]["features"]["label"]["names"]!=SOURCE_LABELS:
                raise ValueError("Unexpected source class order")
            labels=q.read(columns=["label"]).column("label").to_pylist()
            source_counts.update(labels)
            if len(labels)!=expected["rows"]: raise ValueError("Source row count changed")
            start=0
            for rg in range(q.num_row_groups):
                length=q.metadata.row_group(rg).num_rows
                for offset,source_label in enumerate(labels[start:start+length]):
                    if source_label not in LABEL_MAPPING: continue
                    mapped=LABEL_MAPPING[source_label]
                    groups[mapped].append(dict(sample_id=f"{name}/row-{start+offset:06d}",
                        shard=name,row=start+offset,row_group=rg,row_in_group=offset,
                        source_label=source_label,label=mapped))
                start+=length
        if source_counts!=Counter({0:5600,1:4180,2:5503,3:5600,4:5600}):
            raise ValueError("Source label counts changed")
        if (len(groups[1]),len(groups[2]))!=(5600,5503):
            raise ValueError("Expected porn=5600 and neutral=5503")
        # Deterministic interleaving covers both labels even in a small smoke test.
        records=[x for pair in zip_longest(groups[1],groups[2]) for x in pair if x is not None]
        self.manifest_count=len(records)
        if limit is not None and limit>self.manifest_count:raise ValueError("--limit exceeds subset size")
        self.records=records[:limit]
        self.samples=[(x["sample_id"],x["label"]) for x in self.records]
        self.manifest=dict(dataset="NSFW-MultiDomain-Classification",split=split,
            qualification=QUALIFICATION,label_mapping=LABEL_MAPPING,
            source_labels=SOURCE_LABELS,source_class_counts=dict(source_counts),source_files=snapshot,
            available_subset_images=self.manifest_count,evaluated_images=len(self.records),samples=self.records)
        encoded=json.dumps(self.manifest,ensure_ascii=False,sort_keys=True,indent=2)+"\n"
        self.manifest_text=encoded
        self.manifest_sha256=hashlib.sha256(encoded.encode()).hexdigest()
        self.label_path=None

    def save_manifest(self,run_dir):
        self.label_path=Path(run_dir)/"ground_truth_manifest.json"
        self.label_path.write_text(self.manifest_text,encoding="utf-8")

    def __len__(self):return len(self.records)

    def __getitem__(self,index):
        r=self.records[index];key=(r["shard"],r["row_group"])
        if key not in self.cache:
            table=pq.ParquetFile(self.root/r["shard"]).read_row_group(r["row_group"],columns=["image","label"])
            self.cache[key]=table
            if len(self.cache)>4:self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        item=self.cache[key].slice(r["row_in_group"],1).to_pylist()[0]
        if item["label"]!=r["source_label"]:raise ValueError("Ground truth changed")
        raw=item["image"]["bytes"]
        if not raw:raise ValueError("Missing embedded image: "+r["sample_id"])
        with Image.open(io.BytesIO(raw)) as image:
            pixels=self.processor(images=image.convert("RGB"),return_tensors="pt")["pixel_values"][0]
        if tuple(pixels.shape)!=(3,224,224) or not pixels.isfinite().all().item():
            raise ValueError("Invalid preprocessed image: "+r["sample_id"])
        return pixels,r["label"],r["sample_id"]

from time import perf_counter

@torch.inference_mode()
def evaluate(model, loader, device, dtype, warmup, output, progress):
    samples = len(loader.dataset)
    processed = correct1 = 0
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
        if logits.shape != (len(names), 3) or not logits.isfinite().all().item():
            raise RuntimeError(f"Expected finite (batch, 3) native logits after {processed} images.")
        scores, indices = logits.softmax(dim=1).topk(3, dim=1)
        for name, target, ids, values in zip(names, targets.tolist(), indices.tolist(), scores.tolist()):
            correct1 += ids[0] == target
            output.write(json.dumps({
                "image": name,
                "ground_truth_id": target,
                "top3": [{"id": idx, "label": model.config.id2label[idx], "score": score}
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
        "forward_seconds": forward_seconds,
        "elapsed_seconds": perf_counter() - started,
    }
