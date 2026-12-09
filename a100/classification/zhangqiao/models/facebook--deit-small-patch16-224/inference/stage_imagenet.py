import argparse
import concurrent.futures
import csv
import hashlib
import json
import shutil
import time
from pathlib import Path

import pyarrow.parquet as parquet

environment = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description="Prepare the verified ImageNet-1K validation cache.")
parser.add_argument(
    "--source", type=Path, default=environment.parents[4] / "dataset/imagenet-1k"
)
parser.add_argument("--cache-root", type=Path, default=Path.home() / ".cache/zhangqiao-classification")
args = parser.parse_args()
source = args.source.resolve()
cache = args.cache_root.resolve() / "imagenet-1k"
shards_dir = args.cache_root.resolve() / "parquet"
cache.mkdir(parents=True, exist_ok=True)
shards_dir.mkdir(parents=True, exist_ok=True)
status = {'state': 'checking_metadata', 'source': str(source), 'cache': str(cache), 'shards_completed': 0, 'images_verified': 0}

def save():
    (cache/'dataset_cache_status.json').write_text(json.dumps(status, indent=2)+'\n')

def sha256(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            value.update(block)
    return value.hexdigest()

save()
manifest = cache/'hf_labels.csv'
shutil.copyfile(source/'hf_labels.csv', manifest)
source_report = json.loads((source/'preparation_report.json').read_text())
manifest_hash = sha256(manifest)
if manifest_hash != source_report['label_manifest_sha256']:
    raise RuntimeError('ImageNet source manifest hash mismatch')
meta = cache/'meta'
meta.mkdir(exist_ok=True)
for path in (environment/'imagenet_meta').iterdir():
    shutil.copyfile(path, meta/path.name)
mapping = json.loads((meta/'class_to_idx.json').read_text())
samples = {}
for line in (meta/'val.txt').read_text().splitlines():
    relative, label = line.split()
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts or mapping[path.parent.name] != int(label):
        raise RuntimeError('Invalid MLU ImageNet validation manifest')
    samples[path.stem] = {'relative': relative, 'label': int(label)}
with manifest.open(encoding='utf-8-sig', newline='') as stream:
    rows = list(csv.DictReader(stream))
if len(samples) != 50000 or len(rows) != 50000:
    raise RuntimeError('Expected 50000 ImageNet validation images')
lookup = {}
for row in rows:
    identity = Path(row['file_name']).stem.removesuffix('_'+row['wnid'])
    target = samples[identity]
    if target['label'] != int(row['class_id']) or mapping[row['wnid']] != target['label']:
        raise RuntimeError('MLU/HF ImageNet class mismatch: '+identity)
    row['relative'] = target['relative']
    lookup[(row['source_shard'], int(row['source_row']))] = row
if len(lookup) != 50000:
    raise RuntimeError('Duplicate source rows')
for name in mapping:
    (cache/'val'/name).mkdir(parents=True, exist_ok=True)
status['state'] = 'copying_and_verifying_images'
status['manifest_sha256'] = manifest_hash
status['mlu_metadata_sha256'] = {p.name: sha256(p) for p in meta.iterdir()}
save()

def extract(shard):
    local = shards_dir/shard.name
    if not local.exists() or local.stat().st_size != shard.stat().st_size:
        temporary = local.with_suffix('.part')
        shutil.copyfile(shard, temporary)
        temporary.replace(local)
    count = 0
    for batch in parquet.ParquetFile(local).iter_batches(batch_size=64, columns=['image','label']):
        for record in batch.to_pylist():
            expected = lookup[(shard.name, count)]
            if int(record['label']) != int(expected['class_id']):
                raise RuntimeError('Parquet label mismatch')
            image_bytes = record['image']['bytes']
            if hashlib.sha256(image_bytes).hexdigest() != expected['image_sha256']:
                raise RuntimeError('Image bytes differ: '+expected['file_name'])
            target = cache/'val'/expected['relative']
            target.write_bytes(image_bytes)
            count += 1
    return shard.name, count

started = time.monotonic()
shards = sorted((source/'data').glob('validation-*.parquet'))
if len(shards) != 14:
    raise RuntimeError('Expected all 14 ImageNet validation Parquet shards')
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
    futures = [executor.submit(extract, shard) for shard in shards]
    for future in concurrent.futures.as_completed(futures):
        name, count = future.result()
        status['shards_completed'] += 1
        status['images_verified'] += count
        print('SHARD_COMPLETE', name, count, 'TOTAL', status['images_verified'], flush=True)
        save()
if status['images_verified'] != 50000:
    raise RuntimeError('Incomplete staged dataset')
missing = [entry['relative'] for entry in samples.values() if not (cache/'val'/entry['relative']).is_file()]
if missing:
    raise RuntimeError('Missing staged images')
status.update(state='completed', seconds=time.monotonic()-started)
save()
(cache/'cache_complete.json').write_text(json.dumps(status, indent=2)+'\n')
print(json.dumps(status, indent=2), flush=True)
