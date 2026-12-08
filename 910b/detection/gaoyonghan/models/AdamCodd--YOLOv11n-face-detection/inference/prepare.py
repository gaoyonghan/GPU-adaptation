#!/usr/bin/env python3
"""Model-local output conversion, invoked automatically by inference.py."""
import argparse
import json
from pathlib import Path
import sys

MODEL = Path(__file__).resolve().parents[1]
CONFIG = json.loads(Path(__file__).with_name('entrypoint.json').read_text())
sys.path.insert(0, str(MODEL / 'inference/output_format'))

def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)

def verify_native_completion(root, phase):
    state = json.loads((root / "m026/status.json").read_text())
    expected = "partial_complete" if phase == "smoke" else "complete"
    if state.get("phase") != phase or state.get("state") != expected:
        raise RuntimeError(f"Expected {phase} native status {expected} in {root}.")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--phase', choices=['full', 'smoke'], default='full')
    args = parser.parse_args()
    root = args.run_dir.resolve()
    bundles = []
    exchanges = []
    result = {'task': CONFIG['task'], 'sequence': CONFIG['sequence'], 'phase': args.phase, 'state': 'failed', 'bundles': []}
    try:
        verify_native_completion(root, args.phase)
        import detection
        import prepare_detection as preparation
        from model_paths import values

        report = detection.finalize_run(root, CONFIG['sequence'], args.phase, run_success=True)
        if not report or report.get('state') != 'exported':
            raise RuntimeError(json.dumps(report, ensure_ascii=False))
        exchanges = [(root / row['output']).resolve() for row in report['items']]
        config = {'dataset_root': values()['__DATASET_ROOT__'], 'phase': args.phase}
        prepared = preparation.score_model_run(root, CONFIG['sequence'], config, sys.executable, score=False)
        if prepared.get('state') != 'prepared':
            raise RuntimeError(json.dumps(prepared, ensure_ascii=False))
        bundles = [Path(row['bundle']).resolve() for row in prepared['items']]
        if not bundles:
            raise RuntimeError('No standardized scoring bundles produced')
        if any(not p.is_relative_to(root) for p in bundles):
            raise RuntimeError('Standardized bundle escaped the selected run directory')
        for bundle in bundles:
            for name in ('protocol.json', 'annotations.json', 'predictions.json'):
                if not (bundle / name).is_file():
                    raise RuntimeError('Incomplete standardized output: ' + str(bundle / name))
        result.update(state='completed', scoring_ready=True, bundles=[str(p.relative_to(root)) for p in bundles], exchanges=[str(p.relative_to(root)) for p in exchanges])
        write(root / 'inference_output.json', result)
    except BaseException as exc:
        result.update(state='failed', reason=str(exc), bundles=[])
        write(root / 'inference_output.json', result)
        raise

if __name__ == '__main__':
    main()
