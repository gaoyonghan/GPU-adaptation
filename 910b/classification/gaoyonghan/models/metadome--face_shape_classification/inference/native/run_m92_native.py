#!/usr/bin/env python3
"""Run untouched HuggingPics validation classes with local M92 weights and frozen test data."""
import argparse
import ast
import hashlib
import importlib.metadata
import io
import json
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import time
import zipfile

from run_m92 import HERE, audit, save, sha256


def native_collator(path, expected_sha):
    import torch
    if sha256(path) != expected_sha:
        raise ValueError('HuggingPics source checksum differs')
    nodes = []
    for cell in json.loads(path.read_text())['cells']:
        source = ''.join(cell.get('source', []))
        if cell['cell_type'] == 'code' and 'class ImageClassificationCollator' in source:
            nodes.extend(n for n in ast.parse(source).body
                         if isinstance(n, ast.ClassDef) and n.name == 'ImageClassificationCollator')
    if len(nodes) != 1:
        raise ValueError('Expected exactly one HuggingPics collator')
    namespace = {'__name__': __name__, 'torch': torch}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['ImageClassificationCollator']


def validate(model, rows, processor, collator, data_zip, out, spec, device):
    import torch
    from torch.utils.data import DataLoader, Dataset
    from PIL import Image
    out.mkdir()
    predictions = []
    loss_total = forward_seconds = 0.0
    started = time.monotonic()
    with zipfile.ZipFile(data_zip) as z, (out / 'predictions.jsonl').open('x') as handle:
        class Images(Dataset):
            def __len__(self):
                return len(rows)

            def __getitem__(self, i):
                row = rows[i]
                payload = z.read(row['member'])
                if hashlib.sha256(payload).hexdigest() != row['sha256']:
                    raise ValueError('Frozen test image changed')
                with Image.open(io.BytesIO(payload)) as im:
                    return im.convert('RGB'), row['target']

        loader = DataLoader(Images(), batch_size=spec['batch_size'], shuffle=False,
                            num_workers=spec['num_workers'], collate_fn=collator(processor))
        with torch.inference_mode():
            for batch in loader:
                labels = batch.pop('labels')
                inputs = {name: value.to(device) for name, value in batch.items()}
                torch.npu.synchronize(device)
                tick = time.perf_counter()
                with torch.autocast(device_type='npu',dtype=torch.float16):
                    logits = model(**inputs).logits
                torch.npu.synchronize(device)
                forward_seconds += time.perf_counter() - tick
                logits = logits.float().cpu()
                if logits.shape != (len(labels), 5) or not torch.isfinite(logits).all():
                    raise ValueError('Invalid model output')
                loss_total += torch.nn.functional.cross_entropy(logits, labels, reduction='sum').item()
                for target, pred in zip(labels.tolist(), logits.argmax(1).tolist(), strict=True):
                    row = rows[len(predictions)]
                    if target != row['target']:
                        raise ValueError('Label order differs from the frozen manifest')
                    predictions.append(pred)
                    handle.write(json.dumps(dict(row, prediction=pred)) + '\n')
                if len(predictions) % 200 == 0 or len(predictions) == len(rows):
                    handle.flush()
                    print(f'[m92 native] {len(predictions)}/{len(rows)}', flush=True)
                save(out / 'status.json', {'state': 'running', 'processed': len(predictions), 'images': len(rows)})
    if len(predictions) != len(rows):
        raise ValueError('Validation coverage differs from the frozen manifest')
    correct = sum(p == r['target'] for p, r in zip(predictions, rows, strict=True))
    exact = correct / len(rows)
    elapsed = time.monotonic() - started
    result = dict(native_val_acc_percent=100 * exact, native_val_loss=loss_total / len(rows),
                  exact_top1_accuracy_percent=100 * exact, correct=correct, images=len(rows),
                  elapsed_s=elapsed, predictions_sha256=sha256(out / 'predictions.jsonl'))
    save(out / 'timing.json', {'forward_seconds': forward_seconds, 'timed_images': len(rows),
                              'inference_e2e_seconds': elapsed, 'forward_method': 'synchronized NPU perf_counter'})
    save(out / 'status.json', {'state': 'complete' if len(rows) == 1000 else 'partial_complete',
                              'processed': len(rows), 'images': len(rows)})
    return result, predictions


def main():
    spec = json.loads((HERE / 'models_m92_native.json').read_text())
    base = json.loads((HERE / 'models_m92.json').read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--describe', action='store_true')
    p.add_argument('--preflight', action='store_true')
    p.add_argument('--max-images', type=int, default=0)
    p.add_argument('--device', default='npu:0')
    p.add_argument('--output-root', type=Path, required=True)
    args = p.parse_args()
    if args.describe:
        print(json.dumps({'native_protocol': spec, 'frozen_model_and_data': base}, ensure_ascii=False, indent=2))
        return
    if not 0 <= args.max_images <= 1000:
        p.error('MAX_IMAGES须为0到1000')
    versions = {name: importlib.metadata.version(name) for name in spec['dependencies']}
    source = args.output_root / 'assets' / 'HuggingPics.ipynb'
    source.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        part = source.with_suffix('.ipynb.part')
        bundled = HERE / 'HuggingPics.ipynb'
        if sha256(bundled) != spec['source_sha256']: raise ValueError('Bundled source checksum mismatch')
        shutil.copy2(bundled, part)
        if sha256(part) != spec['source_sha256']:
            raise ValueError('下载源码哈希异常，保留文件停止')
        part.replace(source)
    collator = native_collator(source, spec["source_sha256"])
    # The original pipeline used sklearn; native validation uses TorchMetrics instead.
    base_versions = {name: version for name, version in base['versions'].items() if name != 'scikit-learn'}
    rows, _ = audit(dict(base, versions=base_versions))
    baseline = Path(spec['baseline'])
    if sha256(baseline / 'predictions.jsonl') != spec['baseline_predictions_sha256']:
        raise ValueError('旧结果对照变化')
    if rows != json.loads((baseline / 'manifest.json').read_text()):
        raise ValueError('新旧测试图或标签不一致')
    import torch
    import torch_npu
    from transformers import ViTFeatureExtractor, ViTForImageClassification
    processor = ViTFeatureExtractor.from_pretrained(base['model_path'], local_files_only=True)
    if args.preflight:
        print('原生类、依赖、数据与对照预检通过；未加载模型或运行前向。', flush=True)
        return
    if not args.device.startswith('npu:') or not args.device[4:].isdigit() or not torch.npu.is_available():
        p.error('An available Ascend npu:x device is required')
    device = torch.device(args.device)
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    torch.manual_seed(spec['seed'])
    if args.max_images == 10:
        sample_ids = {row['member'] for label in range(5)
                      for row in [v for v in rows if v['target'] == label][:2]}
        selected = [r for r in rows if r['member'] in sample_ids]
    else:
        selected = rows[:args.max_images] if args.max_images else rows
    full = len(selected) == 1000
    out = args.output_root / ('full' if full else 'smoke') / datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    for name in ['run_m92_native.py', 'models_m92_native.json', 'run_m92.py', 'models_m92.json']:
        shutil.copy2(HERE / name, out / name)
    shutil.copy2(source, out / source.name)
    protocol = dict(spec, model_and_data=base, versions={**base_versions, **versions},
        hf32=False, device=str(device), device_name=torch.npu.get_device_name(device), torch_npu=torch_npu.__version__,
        preprocessing='HuggingPics collator + local ViTFeatureExtractor; ImageFolder-compatible RGB without EXIF transpose',
        snapshot_sha256={f.name: sha256(f) for f in out.iterdir() if f.is_file()})
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    protocol['protocol_fingerprint'] = fingerprint
    save(out / 'protocol.json', protocol)
    save(out / 'manifest.json', selected)
    save(out / 'status.json', {'state': 'running', 'protocol_fingerprint': fingerprint})
    try:
        model, info = ViTForImageClassification.from_pretrained(base['model_path'], local_files_only=True,
            use_safetensors=True, torch_dtype=torch.float32, attn_implementation='eager', output_loading_info=True)
        if any(info.values()):
            raise ValueError(f'模型与权重不严格匹配：{info}')
        model.to(device).eval()
        result, predictions = validate(model, selected, processor, collator, base['zip_path'],
                                       out / ('evaluation' if full else 'smoke_check'), spec, device)
        if full:
            old = [json.loads(line) for line in (baseline / 'predictions.jsonl').read_text().splitlines()]
            old_acc = 100 * sum(r['prediction'] == r['target'] for r in old) / len(old)
            result.update(model_number=92, fidelity=spec['fidelity'], dataset_relation=spec['dataset_relation'],
                officially_comparable=False, official_reference=base['official_reference'], official_difference_pp=None,
                baseline_top1_percent=old_acc, baseline_difference_pp=result['exact_top1_accuracy_percent'] - old_acc,
                changed_predictions=sum(a != b['prediction'] for a, b in zip(predictions, old, strict=True)), protocol_fingerprint=fingerprint)
            save(out / 'metrics.json', result)
            print(f"原生val_acc={result['native_val_acc_percent']:.4f}%，旧结果={old_acc:.4f}%", flush=True)
        save(out / 'status.json', {'state': 'complete' if full else 'partial_complete', 'images': len(selected),
                                   'protocol_fingerprint': fingerprint, 'officially_comparable': False})
        print(f'结果：{out}', flush=True)
    except Exception as exc:
        save(out / 'status.json', {'state': 'failed', 'error': f'{type(exc).__name__}: {exc}', 'protocol_fingerprint': fingerprint})
        raise


if __name__ == '__main__':
    main()
