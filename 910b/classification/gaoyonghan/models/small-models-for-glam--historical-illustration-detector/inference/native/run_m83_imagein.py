#!/usr/bin/env python3
"""M83: all published ImageIN rows; not a held-out evaluation."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path

def sha256(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def rows(spec, with_images=False):
    import pyarrow.parquet as pq
    columns = ['id', 'choice', 'image', 'manifest_url', 'annotation_id']
    if with_images:
        columns.append('loaded_image')
    for name in sorted(spec['dataset_files_sha256']):
        row_index = 0
        for batch in pq.ParquetFile(Path(spec['dataset_path']) / name).iter_batches(
                batch_size=1 if with_images else 128, columns=columns):
            for row in batch.to_pylist():
                row['parquet_file'], row['parquet_row_0based'] = name, row_index
                row_index += 1
                yield row


def validate_data(spec):
    for root, entries in ((spec['model_path'], spec['model_files_sha256']),
                          (spec['dataset_path'], spec['dataset_files_sha256'])):
        for name, expected in entries.items():
            if sha256(Path(root) / name) != expected:
                raise ValueError(f'文件哈希不符: {root}/{name}')
    config = json.loads((Path(spec['model_path']) / 'config.json').read_text())
    if config['id2label'] != {str(i): label for i, label in enumerate(spec['id_to_label'])}:
        raise ValueError('模型类别配置变化')
    ids, counts = set(), Counter()
    for row in rows(spec):
        if row['id'] in ids or row['choice'] not in spec['id_to_label']:
            raise ValueError(f'重复ID或未知choice: {row["id"]}')
        ids.add(row['id'])
        counts[row['choice']] += 1
    if len(ids) != spec['images'] or dict(counts) != spec['class_counts']:
        raise ValueError(f'数据数量不符: {len(ids)}, {counts}')
    return counts


def inputs_for_row(row, processor):
    from PIL import Image
    payload = row['loaded_image']['bytes']
    if not payload:
        raise ValueError(f'缺少内嵌图片: id={row["id"]}；不会联网抓取或跳过')
    with Image.open(io.BytesIO(payload)) as image:
        image.load()
        rgb = image.convert('RGB')
    try:
        inputs = processor(images=rgb, return_tensors='pt')
    finally:
        rgb.close()
    import torch
    values = inputs['pixel_values']
    if values.shape != (1, 3, 224, 224) or values.dtype != torch.float32 or not torch.isfinite(values).all():
        raise ValueError('预处理输出异常')
    return inputs, hashlib.sha256(payload).hexdigest()


def score(targets, predictions):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    if not targets or len(targets) != len(predictions) or any(x not in (0, 1) for x in targets + predictions):
        raise ValueError('计分输入无效')
    tn, fp, fn, tp = confusion_matrix(targets, predictions, labels=[0, 1]).ravel().tolist()
    accuracy = float(accuracy_score(targets, predictions))
    f1 = float(f1_score(targets, predictions, average='binary', pos_label=1, zero_division=0))
    denominator = 2 * tp + fp + fn
    if abs(accuracy - (tp + tn) / len(targets)) > 1e-12 or abs(f1 - (2 * tp / denominator if denominator else 0)) > 1e-12:
        raise ValueError('计分交叉检查失败')
    return dict(accuracy=accuracy, accuracy_percent=100 * accuracy, f1_illustrated=f1,
                f1_illustrated_percent=100 * f1, correct=tp + tn, images=len(targets),
                confusion_matrix=[[tn, fp], [fn, tp]],
                confusion_matrix_label_order=['not-illustrated', 'illustrated'])
