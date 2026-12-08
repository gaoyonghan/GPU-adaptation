#!/usr/bin/env python3
"""Run this model's recorded inference and publish standardized outputs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

MODEL = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL / "inference"))
CONFIG = json.loads((MODEL / 'inference/entrypoint.json').read_text())

def replace_option(args, name, value):
    result = []
    i = 0
    while i < len(args):
        if args[i] == name:
            i += 2
        elif args[i].startswith(name + '='):
            i += 1
        else:
            result.append(args[i])
            i += 1
    return result + [name, str(value)]

def publish(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)

def main():
    os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--output-root', type=Path, help='Run directory; relative paths start at this model folder')
    parser.add_argument('--prepare-only', action='store_true', help='Convert a completed existing native run without inference')
    parser.add_argument('--phase', choices=['smoke', 'full'])
    parser.add_argument('--max-images', type=int)
    parser.add_argument('--device', choices=['npu:0'], default='npu:0')
    parser.add_argument('--show-command', action='store_true', help='Print preserved commands without running them')
    parser.add_argument('--dtype', choices=['float32', 'float16'])
    args = parser.parse_args()
    limit = args.max_images
    phase = args.phase or ('smoke' if limit else 'full')
    if limit is None:
        limit = 10 if phase == 'smoke' else 0
    if limit < 0 or (phase == 'smoke') != (limit > 0):
        parser.error('--max-images must be positive for smoke and 0 for full')

    default_root = 'result/run_smoke' if phase == 'smoke' else 'result/run_910b_001'
    root = args.output_root or Path(os.environ.get('MODEL_OUTPUT_ROOT', default_root))
    root = (MODEL / root).resolve()
    if args.prepare_only:
        manifest = root / 'inference_output.json'
        if not manifest.is_file() or json.loads(manifest.read_text()).get('phase') != phase:
            parser.error(f'Run directory belongs to a different phase: {root}')
    elif not args.show_command:
        try:
            root.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error(f'Run directory already exists: {root}. Choose a new --output-root.')
    os.environ['MODEL_OUTPUT_ROOT'] = str(root)

    from model_paths import expand, values
    mapping = values()
    record, = CONFIG['commands']
    command = [expand(value, mapping) for value in record['arguments']]
    command = replace_option(command, '--max-images', limit)
    command = replace_option(command, '--device', args.device)
    if args.dtype is not None:
        command = replace_option(command, '--dtype', args.dtype)
    environment = dict(os.environ)
    environment.update({key: expand(value, mapping) for key, value in record['environment'].items()})
    bundled_overlays = Path(sys.prefix) / 'overlays'
    default_overlay_root = bundled_overlays if bundled_overlays.is_dir() else Path(sys.prefix).parent
    environment_root = Path(os.environ.get('MODEL_OVERLAY_ROOT', default_overlay_root))
    overlays = [str((environment_root / name).resolve()) for name in CONFIG['overlays']]
    environment['PYTHONPATH'] = os.pathsep.join(overlays + ([environment['PYTHONPATH']] if environment.get('PYTHONPATH') else []))
    environment['BENCH_UNIFIED_SCORING'] = '1'
    environment['BENCH_SCORING_CAPTURE_ROOT'] = str(root / 'scoring_inputs')
    if args.show_command:
        print(json.dumps({'commands': [command], 'output_root': str(root), 'phase': phase}, ensure_ascii=False, indent=2))
        return
    status = root / 'inference_output.json'
    publish(status, {'state': 'running', 'task': CONFIG['task'], 'sequence': CONFIG['sequence'], 'phase': phase, 'bundles': []})
    try:
        if not args.prepare_only:
            subprocess.run(command, cwd=MODEL, env=environment, check=True)
        subprocess.run([sys.executable, str(MODEL / 'inference/prepare.py'), '--run-dir', str(root), '--phase', phase], cwd=MODEL, check=True)
        result = json.loads(status.read_text())
        if result.get('state') != 'completed':
            raise RuntimeError('Standardized output preparation did not complete')
        print('Standardized inference output: ' + str(status))
    except BaseException as exc:
        publish(status, {'state': 'failed', 'task': CONFIG['task'], 'sequence': CONFIG['sequence'], 'phase': phase, 'reason': str(exc), 'bundles': []})
        raise


if __name__ == '__main__':
    main()
