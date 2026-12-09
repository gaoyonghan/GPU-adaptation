import csv, hashlib, io, json
from time import perf_counter
from pathlib import Path
from PIL import Image
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

class BeansDataset(Dataset):
    def __init__(self, root, split, processor, id2label, limit):
        self.root = root.expanduser().resolve(strict=True)
        self.image_dir = self.root
        self.split = split
        self.revision = '27aa014ce09b193e1a6f58112d4a66e0eddb69c5'
        self.processor = processor
        self.label_path = self.root / 'test_labels.csv'
        self.manifest_sha256 = hashlib.sha256(self.label_path.read_bytes()).hexdigest()
        if self.manifest_sha256 != '525897358766a916783e5b8f4d3bf78457ad01d2f9d0e91aae9d7d60a6520eaa':
            raise ValueError('Test manifest checksum mismatch')
        labels = json.loads((self.root / 'model_config.json').read_text())['id2label']
        if {int(k):v for k,v in labels.items()} != id2label:
            raise ValueError('Dataset labels do not match model checkpoint')
        with self.label_path.open(encoding='utf-8', newline='') as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 128 or {int(r['class_id']) for r in rows} != {0,1,2}:
            raise ValueError('Expected 128 test images and 3 classes')
        if limit is not None and limit > len(rows): raise ValueError('--limit exceeds available images')
        self.manifest_count = len(rows)
        table = pq.read_table(self.root / 'test-00000-of-00001.parquet', columns=['image','labels','image_file_path'])
        self.samples = []
        self.images = []
        for row in rows[:limit]:
            index = int(row['row_index'])
            item = table.slice(index, 1).to_pylist()[0]
            target = int(row['class_id'])
            name = Path(item['image_file_path']).name
            raw = item['image']['bytes']
            if (item['labels'] != target or id2label[target] != row['label']
                or row['sample_id'] != f'test/{id2label[target]}/{name}'
                or hashlib.sha256(raw).hexdigest() != row['image_sha256']):
                raise ValueError(f'Dataset record mismatch at row {index}')
            self.samples.append((row['sample_id'], target))
            self.images.append(raw)

    def __len__(self): return len(self.samples)

    def __getitem__(self, index):
        name, target = self.samples[index]
        with Image.open(io.BytesIO(self.images[index])) as original:
            pixels = self.processor(images=original.convert('RGB'), return_tensors='pt')['pixel_values'][0]
        if tuple(pixels.shape) != (3, 224, 224) or not pixels.isfinite().all().item():
            raise ValueError(f'Unexpected preprocessing output for {name}')
        return pixels, target, name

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
        if logits.shape != (len(names), 3) or not logits.isfinite().all().item():
            raise RuntimeError(f"Expected finite (batch, 3) native logits after {processed} images.")
        scores, indices = logits.softmax(dim=1).topk(3, dim=1)
        for name, target, ids, values in zip(names, targets.tolist(), indices.tolist(), scores.tolist()):
            correct1 += ids[0] == target
            correct5 += target in ids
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
        "top5_correct": correct5,
        "forward_seconds": forward_seconds,
        "elapsed_seconds": perf_counter() - started,
    }
