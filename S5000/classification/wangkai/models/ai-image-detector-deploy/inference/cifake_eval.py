import hashlib, io, json
from collections import Counter
from pathlib import Path
from time import perf_counter
from PIL import Image
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

class CifakeDataset(Dataset):
    def __init__(self, root, split, processor, id2label, limit):
        self.root = root.expanduser().resolve(strict=True)
        self.image_dir = self.root
        self.split = split
        self.revision = '6eebd6090fe3c0d9d44f899a25f0a34e3c2dad31'
        self.processor = processor
        self.label_path = self.root / 'test-00000-of-00001.parquet'
        h=hashlib.sha256()
        with self.label_path.open('rb') as stream:
            for block in iter(lambda: stream.read(4*1024*1024), b''): h.update(block)
        self.manifest_sha256 = h.hexdigest()
        if self.manifest_sha256 != '7767d5285d009471175ac7985c60367d82a34088f29c67185da7af2c53b7975d':
            raise ValueError('CIFAKE test parquet SHA-256 mismatch')
        if id2label != {0:'artificial',1:'real'}:
            raise ValueError('Unexpected classifier labels')
        f=pq.ParquetFile(self.label_path)
        meta=json.loads(f.schema_arrow.metadata[b'huggingface'])
        if meta['info']['features']['label']['names'] != ['FAKE','REAL']:
            raise ValueError('Unexpected source label order')
        table=f.read(columns=['image','label'])
        labels=table.column('label').to_pylist()
        if len(labels)!=20000 or Counter(labels)!={0:10000,1:10000}:
            raise ValueError('Expected 20,000 balanced test images')
        self.manifest_count=len(labels)
        if limit is not None and limit>len(labels): raise ValueError('--limit exceeds available images')
        # Interleave classes so a small smoke test covers both labels.
        groups=[[i for i,v in enumerate(labels) if v==category] for category in (0,1)]
        indices=[i for pair in zip(*groups) for i in pair]
        if limit is not None: indices=indices[:limit]
        self.samples=[]
        self.images=[]
        for i in indices:
            item=table.slice(i,1).to_pylist()[0]
            raw=item['image']['bytes']
            if not raw: raise ValueError(f'Empty image at row {i}')
            self.samples.append((f'test/{i:06d}',item['label']))
            self.images.append(raw)

    def __len__(self): return len(self.samples)

    def __getitem__(self,index):
        name,target=self.samples[index]
        with Image.open(io.BytesIO(self.images[index])) as image:
            pixels=self.processor(images=image.convert('RGB'),return_tensors='pt')['pixel_values'][0]
        if tuple(pixels.shape)!=(3,256,256) or not pixels.isfinite().all().item():
            raise ValueError(f'Unexpected preprocessing output for {name}')
        return pixels,target,name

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
