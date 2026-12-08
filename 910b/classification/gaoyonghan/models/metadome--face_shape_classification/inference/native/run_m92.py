#!/usr/bin/env python3
"""Load and verify the frozen M92 model and test data."""
from collections import Counter
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def audit(spec):
    from PIL import Image
    from transformers import ViTImageProcessor
    from safetensors import safe_open
    versions = {k: importlib.metadata.version(k) for k in spec['versions']}
    # Record the current unified environment without enforcing the historic lockfile.
    spec['runtime_versions'] = versions
    root = Path(spec['model_path'])
    for name, expected in spec['files_sha256'].items():
        if sha256(root / name) != expected:
            raise ValueError(f'模型文件变化：{name}')
    config = json.loads((root / 'config.json').read_text())
    if config['id2label'] != {str(i): label for i, label in enumerate(spec['labels'])}:
        raise ValueError('模型类别映射不符')
    with safe_open(root / 'model.safetensors', framework='pt') as f:
        if f.get_slice('classifier.weight').get_shape() != [5, 768]:
            raise ValueError('权重分类头不是5类')
    path = Path(spec['zip_path'])
    print('核验ZIP、1000张测试图及标签（只读校验）', flush=True)
    if sha256(path) != spec['zip_sha256']:
        raise ValueError('数据包SHA256不符')
    processor = ViTImageProcessor.from_pretrained(root, local_files_only=True)
    rows = []
    with zipfile.ZipFile(path) as z:
        if len(z.namelist()) != len(set(z.namelist())):
            raise ValueError('ZIP有重名路径')
        for name in sorted(z.namelist()):
            if not name.startswith(spec['split'] + '/') or not name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            parts = Path(name).parts
            if len(parts) != 4 or parts[-2] not in spec['labels']:
                raise ValueError(f'非预期标签/路径：{name}')
            payload = z.read(name)
            with Image.open(io.BytesIO(payload)) as im:
                rgb = im.convert('RGB')
                rgb.load()
                if not rows and processor(images=rgb, return_tensors='pt')['pixel_values'].shape != (1, 3, 224, 224):
                    raise ValueError('预处理尺寸不符')
            rows.append({'member': name, 'target': spec['labels'].index(parts[-2]),
                         'target_label': parts[-2], 'sha256': hashlib.sha256(payload).hexdigest(),
                         'source_dataset': spec['dataset'], 'source_split': spec['split']})
    if len(rows) != spec['images'] or dict(Counter(r['target_label'] for r in rows)) != spec['class_counts']:
        raise ValueError('测试集数量或类别覆盖不符')
    if len({r['sha256'] for r in rows}) != len(rows):
        raise ValueError('测试集出现字节相同的重复图')
    print(json.dumps({'status': 'preflight_ready', 'images': len(rows), 'class_counts': spec['class_counts'],
                      'dataset_relation': spec['dataset_relation']}, ensure_ascii=False), flush=True)
    return rows, processor
