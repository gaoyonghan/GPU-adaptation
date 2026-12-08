"""Prepare a pinned labeled evaluation scope without changing model labels."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import zipfile
from PIL import Image
from download_assets import fetch_asset, identity

MODEL = Path(__file__).resolve().parents[1]
CONFIG = json.loads((MODEL / 'inference/model_config.json').read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify(root):
    source = json.loads((root / 'meta/source.json').read_text())
    rows = json.loads((root / 'meta/samples.json').read_text())
    if source['source'] != CONFIG['dataset_source'] or source['dataset_name'] != CONFIG['dataset_name']:
        raise ValueError('Existing dataset provenance differs; nothing overwritten')
    if digest(root / 'meta/samples.json') != source['samples_sha256']:
        raise ValueError('Dataset annotation manifest was changed')
    if len(rows) != source['selected_images'] or len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('Dataset scope is incomplete or duplicated')
    for row in rows:
        p = root / row['relative_path']
        if root.resolve() not in p.resolve().parents or p.is_symlink() or digest(p) != row['sha256']:
            raise ValueError('Dataset file changed: ' + row['relative_path'])
    return source


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, required=True)
    args = parser.parse_args()
    root = args.dataset.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / '.prepare.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root / 'meta/source.json').exists():
        source = verify(root)
        print('Verified existing evaluation scope:', source['selected_images'], source['selected_class_counts'], flush=True)
        return
    if (root / 'images').exists():
        raise ValueError('Existing images have no verified manifest; refusing overwrite')
    spec = CONFIG['dataset_source']
    rows, excluded, original = [], Counter(), 0
    with tempfile.TemporaryDirectory(prefix='.prepare-', dir=root) as tmp:
        stage = Path(tmp)

        def add(raw, sid, label, suffix='.jpg'):
            if label not in CONFIG['dataset_label_to_model_label']:
                excluded[str(label)] += 1
                return
            with Image.open(io.BytesIO(raw)) as img:
                img.load()
                if spec.get('minimum_original_side') and min(img.size)<spec['minimum_original_side']:
                    excluded['below_native_patch_size:'+label]+=1
                    return
            rel = 'images/' + hashlib.sha256(sid.encode()).hexdigest() + suffix
            target = stage / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise ValueError('Duplicate stable sample identity')
            target.write_bytes(raw)
            rows.append(dict(sample_id=sid, relative_path=rel, label=label,
                             sha256=hashlib.sha256(raw).hexdigest()))

        if spec['kind'] == 'hf_files':
            objects = spec['artifacts']
            original = len(objects)
            selected=[]
            for obj in objects:
                label = PurePosixPath(obj['rfilename']).parts[-2]
                if label not in CONFIG['dataset_label_to_model_label']:
                    excluded[label] += 1
                else:
                    selected.append(obj)
            def fetch_file(obj):
                name=obj['rfilename']
                path=root/'.downloads'/name
                from urllib.parse import quote
                url='https://hf-mirror.com/datasets/{}/resolve/{}/{}?download=true'.format(spec['repo_id'],spec['revision'],quote(name,safe='/'))
                fetch_asset(url,path,obj)
                return path.read_bytes(),name,PurePosixPath(name).parts[-2],PurePosixPath(name).suffix.lower()
            with ThreadPoolExecutor(max_workers=8) as pool:
                tasks={pool.submit(fetch_file,obj):None for obj in selected}
                for i,future in enumerate(as_completed(tasks),1):
                    add(*future.result())
                    tasks.pop(future)
                    if i%100==0 or i==len(selected):print('HF images',i,'/',len(selected),flush=True)
        elif spec['kind'] in ('parquet', 'arrow', 'zip'):
            for art in spec['artifacts']:
                name = art['rfilename']
                path = root / '.downloads' / name
                url = 'https://hf-mirror.com/datasets/{}/resolve/{}/{}?download=true'.format(spec['repo_id'], spec['revision'], name)
                fetch_asset(url, path, art)
                if spec['kind'] in ('parquet','arrow'):
                    if spec['kind']=='parquet':
                        import pyarrow.parquet as pq
                        batches=pq.ParquetFile(path).iter_batches(batch_size=128)
                    else:
                        import pyarrow as pa
                        import pyarrow.ipc as ipc
                        batches=ipc.open_stream(pa.memory_map(str(path),'r'))
                    count = 0
                    for batch in batches:
                        for record in batch.to_pylist():
                            original += 1
                            index=count
                            count += 1
                            if any(record[k] not in values for k,values in spec.get('select_row_values',{}).items()):
                                excluded['outside_selected_row_split'] += 1
                                continue
                            if spec['label_mode']=='inat_file_name':
                                folder=PurePosixPath(record['file_name']).parent.name
                                tokens=folder.split('_')
                                if len(tokens)<8:raise ValueError('Original taxonomic filename is absent')
                                label=' '.join(tokens[6:])
                                cid=record['category_id']
                                if CONFIG['native_labels'].get(str(cid))!=label:raise ValueError('Original iNat category index/species mismatch')
                            elif spec['label_mode']=='string':
                                label=str(record[spec['label_column']])
                            elif spec['label_mode']=='exact_age':
                                value=record[spec['label_column']]
                                if not isinstance(value,int) or not 0<=value<=120:raise ValueError('Invalid exact-age annotation')
                                matches=[v for lo,hi,v in spec['age_bins'] if lo<=value<=hi]
                                if len(matches)>1:raise ValueError('Overlapping age bins')
                                label=matches[0] if matches else 'outside_native_age_bins'
                            elif spec['label_mode'] == 'female':
                                value = record['Female']
                                if value not in (0, 1):
                                    raise ValueError('Female attribute must be binary')
                                label = 'Female' if value else 'Male'
                            else:
                                value = record[spec.get('label_column', 'label')]
                                label = spec['value_to_label'].get(str(value))
                                if label is None:
                                    raise ValueError('Unrecognized raw ground-truth label: ' + str(value))
                            if spec.get('row_split_column') and record[spec['row_split_column']] != spec['split']:
                                raise ValueError('Unexpected row split')
                            image = record[spec.get('image_column','image')]
                            if not isinstance(image, dict) or not image.get('bytes'):
                                raise ValueError('Expected embedded original image bytes')
                            add(image['bytes'], name + ':row=' + str(index), label)
                else:
                    with zipfile.ZipFile(path) as z:
                        for member in z.infolist():
                            parts = PurePosixPath(member.filename).parts
                            if not parts or '..' in parts or member.filename.startswith('/') or '\\' in member.filename or stat.S_ISLNK(member.external_attr >> 16):
                                raise ValueError('Unsafe dataset archive member')
                            if member.is_dir():
                                continue
                            if PurePosixPath(member.filename).suffix.lower() not in ('.jpg', '.jpeg', '.png', '.webp', '.bmp'):
                                if member.filename in spec.get('ignored_zip_members',[]):continue
                                raise ValueError('Unexpected non-image in test archive: ' + member.filename)
                            original += 1
                            label = parts[-2]
                            if spec.get('original_test_filenames') and PurePosixPath(member.filename).name not in spec['original_test_filenames'].get(label,[]):raise ValueError('Image is absent from author original test manifest')
                            add(z.read(member), member.filename, label, PurePosixPath(member.filename).suffix.lower())
        elif spec['kind'] == 'aoss':
            import boto3
            from botocore.config import Config as BotoConfig
            client = boto3.Session(profile_name='zhouyuyan-aoss').client(
                's3', endpoint_url=spec['endpoint'], config=BotoConfig(max_pool_connections=12,
                retries={'max_attempts': 5, 'mode': 'standard'}))
            # This AOSS endpoint supports pagination correctly with ListObjects v1.
            objects = []
            for page in client.get_paginator('list_objects').paginate(Bucket=spec['bucket'], Prefix=spec['prefix']):
                objects.extend(x for x in page.get('Contents', []) if x['Size'] > 0)
            objects.sort(key=lambda x:x['Key'])
            if not objects or len({x['Key'] for x in objects}) != len(objects):
                raise ValueError('Invalid complete object listing')
            if len(objects) != spec['expected_images']:
                raise ValueError('AOSS source count changed: ' + str(len(objects)))
            inventory = [[x['Key'], x['Size'], x['ETag']] for x in objects]
            inventory_sha256 = hashlib.sha256(json.dumps(inventory, separators=(',', ':')).encode()).hexdigest()
            if inventory_sha256 != spec['inventory_sha256']:
                raise ValueError('AOSS source object identities changed from the pinned inventory')
            original = len(objects)
            original_etags = {x['Key']: x['ETag'] for x in objects}

            def download(obj):
                key = obj['Key']
                rel = key[len(spec['prefix']):]
                parts = PurePosixPath(rel).parts
                if len(parts) != 2 or parts[0] not in spec['folder_labels'] or '..' in parts:
                    raise ValueError('Unexpected object in selected benchmark partition')
                cache = root / '.downloads/aoss' / rel
                etag = obj['ETag'].strip('"')
                raw = cache.read_bytes() if cache.is_file() else None
                if raw is None or len(raw) != obj['Size'] or (len(etag) == 32 and hashlib.md5(raw).hexdigest() != etag):
                    response = client.get_object(Bucket=spec['bucket'], Key=key, IfMatch=obj['ETag'])
                    raw = response['Body'].read()
                if len(raw) != obj['Size']:
                    raise ValueError('Object size mismatch')
                if len(etag) == 32 and hashlib.md5(raw).hexdigest() != etag:
                    raise ValueError('Object ETag checksum mismatch')
                cache.parent.mkdir(parents=True, exist_ok=True)
                if not cache.exists():
                    cache.write_bytes(raw)
                return raw, rel, spec['folder_labels'][parts[0]], PurePosixPath(rel).suffix.lower()

            with ThreadPoolExecutor(max_workers=8) as pool:
                tasks = {pool.submit(download, obj):None for obj in objects}
                for i, future in enumerate(as_completed(tasks), 1):
                    add(*future.result())
                    tasks.pop(future)
                    if i % 500 == 0 or i == len(objects):
                        print('AOSS images:', i, '/', len(objects), flush=True)
            current = {}
            for page in client.get_paginator('list_objects').paginate(Bucket=spec['bucket'], Prefix=spec['prefix']):
                current.update({x['Key']: x['ETag'] for x in page.get('Contents', []) if x['Size'] > 0})
            if current != original_etags:
                raise ValueError('Source objects changed during preparation')
            (stage / 'object_etags.json').write_text(json.dumps(original_etags, indent=2) + '\n')
        else:
            raise ValueError('Unsupported source kind')
        if original != spec['expected_images'] or not rows:
            raise ValueError('Unexpected original dataset size or no matched labels')
        rows.sort(key=lambda r:r['sample_id'])
        counts = dict(Counter(r['label'] for r in rows))
        if CONFIG.get('require_all_mapped_labels',True) and set(counts) != set(CONFIG['dataset_label_to_model_label']):
            raise ValueError('Not every selected ground-truth class has examples')
        (stage / 'meta').mkdir()
        (stage / 'meta/samples.json').write_text(json.dumps(rows, indent=2) + '\n')
        info = dict(dataset_name=CONFIG['dataset_name'], source=spec, original_images=original,
                    selected_images=len(rows), selected_class_counts=counts, excluded_class_counts=dict(excluded),
                    samples_sha256=digest(stage / 'meta/samples.json'),
                    scope='All matched images from pinned source partition '+spec['split']+'; no prediction-based selection',
                    independence='External evaluation dataset; exact disjointness from unpublished training manifests is not claimed')
        (stage / 'meta/source.json').write_text(json.dumps(info, indent=2) + '\n')
        for child in stage.iterdir():
            child.rename(root / child.name)
    print('Prepared complete evaluation scope:', len(rows), counts, 'excluded:', dict(excluded), flush=True)


if __name__ == '__main__':
    main()
