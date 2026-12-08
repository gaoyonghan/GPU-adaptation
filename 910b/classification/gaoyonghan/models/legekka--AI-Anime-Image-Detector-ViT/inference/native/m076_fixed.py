"""Replay the original 3000 samples using portable, content-verified identities."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import time

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_rows(root, manifest=HERE / 'm076_samples.jsonl', verify=True):
    root = Path(root)
    rows = []
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        rel = PurePosixPath(row['relative_path'])
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Sample path must stay relative to the prepared dataset')
        path = root / str(rel)
        if verify and sha(path) != row['image_sha256']:
            raise ValueError(f'Sample content changed: {rel}')
        rows.append({'path': str(path), 'label': row['label'], 'shard': row['shard'],
                     'generator': row['generator']})
    if len({r['path'] for r in rows}) != len(rows):
        raise ValueError('Duplicate samples in frozen manifest')
    return rows


def main():
    import torch
    import torch_npu
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--model-root', type=Path, required=True)
    parser.add_argument('--device', default='npu:0')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--per-shard', type=int, default=500, choices=[500])
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--max-images', type=int, default=0)
    args = parser.parse_args()
    if not args.device.startswith('npu:') or not args.device[4:].isdigit() or not torch.npu.is_available():
        parser.error('An available Ascend npu:x device is required')
    if not 0 <= args.max_images <= 3000 or args.batch_size < 1 or args.threads < 1:
        parser.error('Invalid sample, batch or thread count')
    torch.set_num_threads(args.threads)
    torch.npu.set_device(args.device)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    meta = json.loads((HERE / 'm076_protocol.json').read_text())
    manifest = HERE / 'm076_samples.jsonl'
    if sha(manifest) != meta['portable_manifest_sha256']:
        raise ValueError('Frozen sample manifest changed')
    archived = PROJECT / 'code_archive/436e3789f7a10f9d_eval_m76_local.py'
    if sha(archived) != meta['archived_runner_sha256']:
        raise ValueError('Archived inference implementation changed')
    rows = load_rows(args.dataset_root / 'm76_animedl_test_v1/prepared')
    shards = ['0050', '0110', '0240']
    if Counter((r['shard'], r['label']) for r in rows) != Counter({(shard, label): 500 for shard in shards for label in [0, 1]}):
        raise ValueError('Expected the original balanced 3000 samples')
    if args.max_images:
        rows = rows[:args.max_images]
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out/'manifest.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    start = time.perf_counter()
    checkpoint = args.model_root / 'legekka/AI-Anime-Image-Detector-ViT'
    processor = AutoImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    model, load_info = AutoModelForImageClassification.from_pretrained(checkpoint, local_files_only=True, output_loading_info=True)
    if any(load_info.get(k) for k in ('missing_keys','mismatched_keys','unexpected_keys','error_msgs')):
        raise ValueError(f'Checkpoint did not load exactly: {load_info}')
    model.to(args.device).eval()
    torch.npu.synchronize(args.device)
    load_seconds = time.perf_counter() - start
    confusion = [[0, 0], [0, 0]]
    by_generator = {}
    forward_seconds = preprocess_seconds = 0.0
    seen = 0
    with (out/'predictions.jsonl').open('x') as predictions, torch.inference_mode():
        for offset in range(0, len(rows), args.batch_size):
            batch = rows[offset:offset+args.batch_size]
            tick = time.perf_counter()
            images = []
            for row in batch:
                with Image.open(row['path']) as image:
                    images.append(image.convert('RGB'))
            inputs = processor(images=images, return_tensors='pt').to(args.device)
            torch.npu.synchronize(args.device)
            preprocess_seconds += time.perf_counter() - tick
            tick = time.perf_counter()
            logits = model(**inputs).logits
            torch.npu.synchronize(args.device)
            forward_seconds += time.perf_counter() - tick
            for row, probability in zip(batch, logits.softmax(dim=1).cpu().tolist(), strict=True):
                target = row['label']
                pred = max(range(len(probability)), key=probability.__getitem__)
                confusion[target][pred] += 1
                scores = by_generator.setdefault(row['generator'], [0, 0])
                scores[0] += pred == target
                scores[1] += 1
                predictions.write(json.dumps(dict(row, prediction=pred, confidence_ai=probability[1]), allow_nan=False)+'\n')
                seen += 1
            if seen % 100 == 0 or seen == len(rows):
                print(f'm76 {seen}/{len(rows)}', flush=True)
    tn, fp = confusion[0]
    fn, tp = confusion[1]
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    result = {'model_number': 76, 'model_id': 'legekka/AI-Anime-Image-Detector-ViT',
              'dataset': 'AnimeDL-2M local prepared test subset', 'shards': shards, 'per_shard_per_label': args.per_shard,
              'images': seen, 'confusion_matrix_real_ai': confusion, 'accuracy': (tp + tn) / seen,
              'precision_ai': prec, 'recall_ai': rec, 'f1_ai': 2 * prec * rec / (prec + rec) if prec and rec else None,
              'by_generator': {k: {'correct': v[0], 'images': v[1], 'accuracy': v[0]/v[1]} for k,v in by_generator.items()},
              'device': args.device, 'load_seconds': load_seconds, 'forward_seconds': forward_seconds,
              'preprocess_seconds': preprocess_seconds, 'total_seconds': time.perf_counter() - start,
              'scope': 'balanced local test-shard subset; excludes inpainting', 'officially_comparable': False,
              'manifest_sha256': sha(out/'manifest.jsonl'), 'predictions_sha256': sha(out/'predictions.jsonl'),
              'sampling_protocol': {'id': 'm076_original_3000_relative_content_v1',
                  'portable_manifest_sha256': sha(manifest), 'original_manifest_sha256': meta['original_manifest_sha256'],
                  'wrapper_sha256': sha(Path(__file__)), 'image_content_verified': True, 'full_original_sample_set': seen == 3000}}
    (out/'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
