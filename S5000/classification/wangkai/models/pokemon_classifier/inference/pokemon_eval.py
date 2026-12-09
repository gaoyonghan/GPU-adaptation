import csv, hashlib, io, json
from time import perf_counter
from PIL import Image
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

class PokemonDataset(Dataset):
    def __init__(self, root, split, processor, id2label, limit):
        self.root = root.expanduser().resolve(strict=True)
        self.image_dir = self.root
        self.split = split
        self.revision = '959ff557b102fc3b4f912d0ca769273be5b9ca7f'
        self.processor = processor
        self.label_path = self.root / 'test_model_compatible.csv'
        self.manifest_sha256 = hashlib.sha256(self.label_path.read_bytes()).hexdigest()
        if self.manifest_sha256 != 'b8020293e322221911d8f81c04478e0c91b348d01abbf0743718454dee65dd71':
            raise ValueError('Compatible test manifest checksum mismatch')
        labels = json.loads((self.root / 'model_config.json').read_text())['id2label']
        if {int(k):v for k,v in labels.items()} != id2label:
            raise ValueError('Dataset labels do not match model checkpoint')
        with self.label_path.open(encoding='utf-8', newline='') as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 2321 or len({int(r['model_class_id']) for r in rows}) != 898:
            raise ValueError('Expected 2,321 test images and 898 classes')
        if limit is not None and limit > len(rows): raise ValueError('--limit exceeds available images')
        self.manifest_count = len(rows)
        table = pq.read_table(self.root / 'test.parquet', columns=['file_name','image_data','label'])
        self.samples = []
        self.images = []
        for row in rows[:limit]:
            index = int(row['row_index'])
            item = table.slice(index, 1).to_pylist()[0]
            target = int(row['model_class_id'])
            if (item['file_name'] != row['file_name'] or item['label'] != target + 1
                or id2label[target] != row['model_label']
                or hashlib.sha256(item['image_data']).hexdigest() != row['image_sha256']):
                raise ValueError(f'Dataset record mismatch at row {index}')
            self.samples.append((f"test/{index:06d}/{item['file_name']}", target))
            self.images.append(item['image_data'])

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
        if logits.shape != (len(names), 898) or not logits.isfinite().all().item():
            raise RuntimeError(f"Expected finite (batch, 898) native logits after {processed} images.")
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
