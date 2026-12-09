import hashlib,json
from collections import defaultdict
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
QUALIFICATION=("PlantNet Meta-Album exact-scientific-name overlap subset: 22 species, 880 images, "
               "not the official iNaturalist 2021 validation split. Original 10000-class logits and ranking preserved. "
               "Predictions outside the 22 ground-truth species remain eligible and count as errors. "
               "Three unmatched source classes excluded; no synonym guessing. Source images are 128x128. "
               "Training-data overlap is unknown; not comparable to model-card iNaturalist validation scores.")

class PlantNetDataset(Dataset):
    def __init__(self,root,processor,labels,limit):
        self.root=Path(root).expanduser().resolve(strict=True)
        self.image_dir=self.root
        self.processor=processor
        self.split="local_plantnet_22_species_overlap"
        self.revision="local_sha256_snapshot"
        snapshot=json.loads((Path(__file__).parent/"dataset_snapshot.json").read_text())
        self.snapshot=snapshot
        if hashlib.sha256((self.root/"metadata.csv").read_bytes()).hexdigest()!=snapshot["metadata_sha256"]:
            raise ValueError("Source annotation CSV changed")
        if len(labels)!=10000:raise ValueError("Expected original 10000 labels")
        groups=defaultdict(list)
        for r in snapshot["samples"]:
            if r["source_label"].replace("_"," ").casefold()!=labels[r["label"]].casefold():
                raise ValueError("Scientific name mapping mismatch")
            f=self.root/r["sample_id"]
            if f.resolve().parent.parent!=self.root or not f.is_file():
                raise ValueError("Invalid dataset image path")
            if hashlib.sha256(f.read_bytes()).hexdigest()!=r["image_sha256"]:
                raise ValueError("Image SHA256 mismatch: "+r["sample_id"])
            groups[r["label"]].append(r)
        if len(groups)!=22 or any(len(x)!=40 for x in groups.values()):
            raise ValueError("Expected 22 species with 40 images each")
        # Cover every species before advancing to the next image of each species.
        records=[sorted(groups[k],key=lambda x:x["sample_id"])[j] for j in range(40) for k in sorted(groups)]
        self.manifest_count=len(records)
        if limit is not None and limit>880:raise ValueError("--limit exceeds overlap subset")
        self.records=records[:limit]
        self.samples=[(r["sample_id"],r["label"]) for r in self.records]
        self.label_path=None
        manifest=dict(dataset="bioclip_meta_album/plantnet",split=self.split,qualification=QUALIFICATION,
            source_metadata="metadata.csv",metadata_sha256=snapshot["metadata_sha256"],
            class_mapping=snapshot["mapping"],excluded_classes=snapshot["excluded_classes"],
            available_subset_images=880,evaluated_images=len(self.records),samples=self.records)
        self.manifest_text=json.dumps(manifest,ensure_ascii=False,sort_keys=True,indent=2)+"\n"
        self.manifest_sha256=hashlib.sha256(self.manifest_text.encode()).hexdigest()
    def save_manifest(self,run_dir):
        self.label_path=Path(run_dir)/"ground_truth_manifest.json"
        self.label_path.write_text(self.manifest_text,encoding="utf-8")
    def __len__(self):return len(self.records)
    def __getitem__(self,index):
        r=self.records[index]
        with Image.open(self.root/r["sample_id"]) as image:
            pixels=self.processor(images=image.convert("RGB"),return_tensors="pt")["pixel_values"][0]
        if tuple(pixels.shape)!=(3,336,336) or not pixels.isfinite().all().item():
            raise ValueError("Invalid image preprocessing")
        return pixels,r["label"],r["sample_id"]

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
        if logits.shape != (len(names), 10000) or not logits.isfinite().all().item():
            raise RuntimeError(f"Expected finite (batch, 10000) native logits after {processed} images.")
        scores, indices = logits.softmax(dim=1).topk(5, dim=1)
        for name, target, ids, values in zip(names, targets.tolist(), indices.tolist(), scores.tolist()):
            correct1 += ids[0] == target
            correct5 += target in ids
            output.write(json.dumps({
                "image": name,
                "ground_truth_id": target,
                "top5": [{"id": idx, "label": model.config.id2label[idx], "score": score}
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
