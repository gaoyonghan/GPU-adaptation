import hashlib, io, json, pickle
from collections import Counter
from time import perf_counter
from PIL import Image
import torch
from torch.utils.data import Dataset

class PlainDataUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError(f'Unexpected pickle global: {module}.{name}')

class FairFaceDataset(Dataset):
    def __init__(self, source, split, processor, id2label, limit):
        self.label_path = source.expanduser().resolve(strict=True)
        self.image_dir = self.label_path.parent
        self.split = split
        self.revision = '1b19d5ff144c0f77eed8860583d1bad21a645559'
        self.processor = processor
        h = hashlib.sha256()
        with self.label_path.open('rb') as f:
            for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
        self.manifest_sha256=h.hexdigest()
        if self.manifest_sha256 != '84872ed6677728e503cef760ae012a49a7c643144313fce2d03fe660a0ebc437':
            raise ValueError('FairFace validation checksum mismatch')
        if id2label != {0:'Female',1:'Male'}:
            raise ValueError('Unexpected model labels')
        with self.label_path.open('rb') as stream: rows=PlainDataUnpickler(stream).load()
        if len(rows)!=10954 or Counter(r['gender'] for r in rows)!={'Female':5162,'Male':5792}:
            raise ValueError('Unexpected FairFace validation distribution')
        ids=[str(row['_id']) for row in rows]
        if len(set(ids))!=len(ids): raise ValueError('Duplicate FairFace sample ids')
        self.manifest_count=len(rows)
        if limit is not None and limit>len(rows): raise ValueError('--limit exceeds available images')
        # Interleave classes in the small smoke check while preserving all full-run records.
        groups=[[r for r in rows if r['gender']==label] for label in ('Female','Male')]
        ordered=[]
        for i in range(max(map(len,groups))):
            for group in groups:
                if i<len(group): ordered.append(group[i])
        if limit is not None: ordered=ordered[:limit]
        self.samples=[(str(r['_id']),0 if r['gender']=='Female' else 1) for r in ordered]
        self.images=[r['img_bytes'] for r in ordered]

    def __len__(self): return len(self.samples)

    def __getitem__(self,index):
        name,target=self.samples[index]
        with Image.open(io.BytesIO(self.images[index])) as image:
            pixels=self.processor(images=image.convert('RGB'),return_tensors='pt')['pixel_values'][0]
        if tuple(pixels.shape)!=(3,224,224) or not pixels.isfinite().all().item():
            raise ValueError(f'Unexpected preprocessing output for {name}: {tuple(pixels.shape)}')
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
