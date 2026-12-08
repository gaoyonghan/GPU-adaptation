#!/usr/bin/env python3
"""Portable single-NPU-device inference entry; results are created on execution."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid

sys.dont_write_bytecode = True
MODEL = Path(__file__).resolve().parent
CONTRIBUTOR = MODEL.parents[1]
TASK = MODEL.parents[2]
CONFIG = json.loads((MODEL / 'inference/model_config.json').read_text())


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    defaults = CONFIG['defaults']
    candidates = [TASK.parent / 'dataset/ImageNet2012', TASK.parent / 'Datasets/ImageNet2012']
    dataset = Path(os.environ['IMAGENET_ROOT']) if os.environ.get('IMAGENET_ROOT') else next(
        (p for p in candidates if p.exists()), candidates[0])
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--dataset', type=Path, default=dataset)
    parser.add_argument('--device', default='npu:0')
    parser.add_argument('--card', type=int, help='NPU device index alias')
    parser.add_argument('--runtime', choices=['auto', 'native'], default='native',
                        help='Run in the currently activated NPU environment')
    parser.add_argument('--batch-size', type=int, default=defaults['batch_size'])
    parser.add_argument('--workers', type=int, default=defaults['workers'])
    parser.add_argument('--warmup', type=int, default=defaults['warmup'])
    parser.add_argument('--limit', '--max-images', type=int, default=0)
    parser.add_argument('--output-root', '--output', type=Path)
    parser.add_argument('--run-name')
    parser.add_argument('--download-only', action='store_true')
    parser.add_argument('--verify-only', action='store_true', help='Verify local weights and dataset without GPU execution')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--show-command', action='store_true')
    parser.add_argument('--evaluate', action='store_true')
    a = parser.parse_args()
    if a.batch_size < 1 or min(a.workers, a.warmup, a.limit) < 0:
        parser.error('batch-size must be positive; workers/warmup/limit must be nonnegative')
    if sum([a.download_only, a.verify_only, a.prepare_only]) > 1:
        parser.error('Choose only one preparation mode')
    if a.card is not None:
        if a.card < 0:
            parser.error('card must be nonnegative')
        if a.device not in ('npu:0', 'npu:' + str(a.card)):
            parser.error('Conflicting device and card options')
        a.device = 'npu:' + str(a.card)
    parts = a.device.split(':')
    if len(parts) != 2 or parts[0] != 'npu' or not parts[1].isdigit():
        parser.error('Expected --device npu:N; 910B NPU execution requires an explicit NPU device')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if a.download_only:
        env.update(HF_HUB_OFFLINE='0', TRANSFORMERS_OFFLINE='0', HF_HUB_DISABLE_XET='1')
        return subprocess.call([sys.executable, '-B', str(MODEL / 'inference/download_weights.py')], env=env)
    if a.output_root is not None and a.run_name is not None:
        parser.error('Use output-root or run-name, not both')
    if a.run_name is not None:
        if Path(a.run_name).name != a.run_name or a.run_name in ('.', '..') or '\\' in a.run_name:
            parser.error('run-name must be one directory name')
        a.output_root = Path('result') / a.run_name
    if a.output_root is None:
        a.output_root = Path('result') / (
            'check_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') if a.limit else 'run_001')
    result = (MODEL / 'result').resolve()
    target = (a.output_root if a.output_root.is_absolute() else MODEL / a.output_root).resolve()
    if target == result or result not in target.parents:
        parser.error('output-root must be a run directory within this model result/')
    a.dataset = a.dataset.resolve()
    if a.show_command:
        print(json.dumps(dict(model=CONFIG['model_id'], device=a.device, dataset=str(a.dataset),
            output_root=str(target), batch_size=a.batch_size, workers=a.workers,
            warmup=a.warmup, limit=a.limit, runtime='native', gpu_validation='pending_until_executed'), indent=2))
        return 0
    sys.path.insert(0, str(CONTRIBUTOR / 'environment'))
    from bootstrap import ensure_shared_evaluator, verify_inputs
    if not a.prepare_only:
        verify_inputs(MODEL, a.dataset)
    ensure_shared_evaluator(CONTRIBUTOR)
    if a.verify_only:
        print('Verified local pinned weights and full 50K/1000-class dataset; no GPU experiment executed.')
        return 0
    if a.prepare_only:
        if not (target / 'protocol.json').is_file():
            parser.error('prepare-only requires an existing output bundle')
    else:
        sys.path.insert(0, str(MODEL / "inference"))
        from device_runtime import check_npu, directory_lock
        check_npu(a.device)
    lock = os.open(MODEL, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error('Another operation is running for this model')
    temporary = None
    try:
        if a.prepare_only:
            output = target
        else:
            temporary = tempfile.TemporaryDirectory(prefix='.inference-', dir=MODEL)
            output = Path(temporary.name) / 'run'
        command = [sys.executable, '-B', str(MODEL / 'inference/run_pipeline.py'),
            '--dataset', str(a.dataset), '--output', str(output), '--device', a.device,
            '--batch-size', str(a.batch_size), '--workers', str(a.workers),
            '--warmup', str(a.warmup), '--limit', str(a.limit)]
        if a.evaluate:
            command.append('--evaluate')
        if a.prepare_only:
            command.append('--prepare-only')
            return subprocess.call(command, env=env)
        state = dict(state='running', task='classification', model=CONFIG['model_id'],
            device=a.device, runtime='native_npu', command=command, dataset=str(a.dataset),
            output_root=str(target), started_at=datetime.now().astimezone().isoformat())
        log_path = Path(temporary.name) / 'inference.log'
        print('Output:', target, flush=True)
        with log_path.open('w', encoding='utf-8') as log:
            process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
            try:
                for line in process.stdout:
                    print(line, end='', flush=True); log.write(line); log.flush()
                code = process.wait()
            except BaseException:
                process.terminate(); process.wait(); raise
        if code:
            state.update(state='failed', return_code=code)
            raise RuntimeError('Inference failed; previous successful result preserved. Exit code: ' + str(code))
        sys.path.insert(0, str(TASK))
        from evaluate import load_bundle
        load_bundle(output)
        manifest = json.loads((output / 'inference_output.json').read_text())
        if manifest.get('state') != 'completed' or manifest.get('bundles') != ['.']:
            raise RuntimeError('Incomplete standardized result')
        summary = output / 'evaluation_summary.json'
        if summary.exists():
            value = json.loads(summary.read_text())
            for item in value['results']:
                item['bundle'] = str(target)
            summary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
        state.update(state='completed', return_code=0, finished_at=datetime.now().astimezone().isoformat())
        (output / 'status.json').write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n')
        log_path.replace(output / 'inference.log')
        backup = MODEL / ('.previous-result-' + uuid.uuid4().hex)
        if target.exists():
            target.rename(backup)
        try:
            target.parent.mkdir(parents=True, exist_ok=True); output.rename(target)
        except BaseException:
            if backup.exists():
                backup.rename(target)
            raise
        if backup.exists():
            shutil.rmtree(backup)
        return 0
    finally:
        if temporary:
            temporary.cleanup()
        os.close(lock)


if __name__ == '__main__':
    sys.exit(main())
