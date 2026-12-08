"""Prepare only the pinned official Beans test split; verify every image."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import zipfile
from PIL import Image
from download_assets import fetch_asset

MODEL = Path(__file__).resolve().parents[1]
CONFIG = json.loads((MODEL / 'inference/model_config.json').read_text())


def inspect(root, labels):
    classes = set(labels.values())
    if classes != {'angular_leaf_spot', 'bean_rust', 'healthy'}:
        raise ValueError('Expected the native three Beans labels')
    if {p.name for p in (root / 'test').iterdir() if p.is_dir()} != classes:
        raise ValueError('Unexpected test class folders')
    hashes, counts = {}, Counter()
    for p in sorted((root / 'test').rglob('*')):
        if p.is_dir():
            continue
        if p.is_symlink() or p.parent.name not in classes or p.parent.parent != root / 'test' or p.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            raise ValueError('Unexpected test file: ' + str(p))
        with Image.open(p) as image:
            image.load()
        hashes[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
        counts[p.parent.name] += 1
    if len(hashes) != 128 or set(counts) != classes:
        raise ValueError('Expected all 128 official test images and all three classes')
    return dict(images=128, classes=3, class_counts=dict(counts), image_sha256=hashes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, required=True)
    args = parser.parse_args()
    root = args.dataset.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / '.prepare.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    labels = json.loads((MODEL / 'weights/config.json').read_text())['id2label']
    source = CONFIG['dataset_source']
    manifest = root / 'meta/source.json'
    if (root / 'test').exists():
        if not manifest.exists():
            raise RuntimeError('Existing test has no provenance; it was not overwritten')
        old = json.loads(manifest.read_text())
        if any(old.get(k) != source[k] for k in ('repo_id', 'revision', 'split')) or old.get('archive_sha256') != source['archive']['lfs']['sha256']:
            raise RuntimeError('Existing test provenance differs; it was not overwritten')
        if inspect(root, labels)['image_sha256'] != old.get('image_sha256'):
            raise RuntimeError('Existing test images were changed')
        print('Verified existing official Beans test: 128 images', flush=True)
        return
    archive = root / '.downloads/test.zip'
    url = 'https://hf-mirror.com/datasets/{}/resolve/{}/data/test.zip?download=true'.format(source['repo_id'], source['revision'])
    fetch_asset(url, archive, source['archive'])
    with tempfile.TemporaryDirectory(prefix='.prepare-test-', dir=root) as temporary:
        stage = Path(temporary)
        with zipfile.ZipFile(archive) as stream:
            for member in stream.infolist():
                parts = PurePosixPath(member.filename).parts
                if not parts or parts[0] != 'test' or '..' in parts or member.filename.startswith('/') or '\\' in member.filename or stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError('Unsafe/non-test archive member')
                dest = stage.joinpath(*parts)
                if member.is_dir():
                    dest.mkdir(parents=True, exist_ok=True)
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with stream.open(member) as src, dest.open('wb') as out:
                        shutil.copyfileobj(src, out)
        info = inspect(stage, labels)
        (stage / 'test').rename(root / 'test')
    info.update(repo_id=source['repo_id'], revision=source['revision'], split='test',
                archive_sha256=source['archive']['lfs']['sha256'], archive_file=source['archive']['rfilename'])
    manifest.parent.mkdir(exist_ok=True)
    manifest.write_text(json.dumps(info, indent=2) + '\n')
    print('Official Beans test ready: 128 images / 3 classes', info['class_counts'], flush=True)


if __name__ == '__main__':
    main()
