#!/usr/bin/env python3
"""Shared preparation entry point; task-specific conversion lives in subdirectories."""
from pathlib import Path
import argparse
import json
import sys

HERE = Path(__file__).resolve().parent
for task in ('detection', 'classification'):
    sys.path.insert(0, str(HERE / task))


def score_model_run(root, sequence, config, python, source_directories=None):
    from classification import write
    try:
        from prepare_classification import registry
        if sequence in registry():
            from prepare_classification import score_model_run as prepare
        else:
            from prepare_detection import score_model_run as prepare
        return prepare(root, sequence, config, python, source_directories)
    except Exception as exc:
        import traceback
        result = dict(sequence=sequence, state='failed', items=[],
                      reason=repr(exc), traceback=traceback.format_exc())
        write(Path(root) / 'unified_scoring.json', result)
        return result


def main():
    # Preserve existing detection preparation subcommands at this shared entry.
    if len(sys.argv) < 2 or sys.argv[1] != 'run':
        from prepare_detection import main as detection_main
        return detection_main()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=['run'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--model', type=int, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--source-directory', action='append')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    result = score_model_run(args.root, args.model, config, sys.executable, args.source_directory)
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(0 if result['state'] in ('completed', 'not_applicable') else 1)


if __name__ == '__main__':
    main()
