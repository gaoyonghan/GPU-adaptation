"""Run logging around the shared CLI; model work remains in pipeline/API."""

import datetime
import json
import os
import platform
import sys
import traceback
import uuid
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from . import cli
from .bundles import write_json
from .context import ModelContext


class Tee:
    def __init__(self, terminal, log):
        self.terminal = terminal
        self.log = log

    def write(self, value):
        self.terminal.write(value)
        self.log.write(value)
        self.flush()
        return len(value)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        return False


def main(model_dir, argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = cli.parser().parse_args(argv)
    context = ModelContext.from_model_dir(model_dir, output_root=args.output_root)
    if args.check:
        print(json.dumps(cli.execute(context, args), ensure_ascii=False))
        return 0
    run = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    directory = context.RESULT_DIR / "runs" / run
    directory.mkdir(parents=True, exist_ok=False)
    record = {
        "state": "running",
        "model": context.MODEL_DIR.name,
        "started_at": datetime.datetime.now().astimezone().isoformat(),
        "command": [
            "python",
            str((context.MODEL_DIR / "inference.py").relative_to(context.PROJECT_ROOT)),
            *argv,
        ],
        "requested_device": args.device,
        "batch_size": args.batch_size,
        "environment": {
            "name": Path(
                os.environ.get("VIRTUAL_ENV")
                or os.environ.get("CONDA_PREFIX")
                or sys.prefix
            ).name,
            "python_version": platform.python_version(),
        },
        "input_scope": {
            "selection": "single image" if args.image else "configured dataset",
            "max_images": args.max_samples,
        },
        "dataset_root": os.path.relpath(context.DATASET_ROOT, context.PROJECT_ROOT),
        "output_directory": os.path.relpath(directory, context.PROJECT_ROOT),
        "log": "stdout.log",
    }
    status = directory / "status.json"
    write_json(status, record)
    try:
        with (
            (directory / "stdout.log").open("x") as log,
            redirect_stdout(Tee(sys.stdout, log)),
            redirect_stderr(Tee(sys.stderr, log)),
        ):
            value = cli.execute(context, args, run_id=run)
            print(json.dumps(value, ensure_ascii=False, indent=2))
        execution = directory / "execution.json"
        if execution.exists():
            record["execution"] = json.loads(execution.read_text())
        ref = directory / "evaluation_bundle.json"
        if ref.exists():
            bundle = (directory / json.loads(ref.read_text())["bundle"]).resolve()
            if not bundle.is_relative_to(context.RESULT_DIR):
                raise ValueError("Evaluation bundle outside model results")
            record["evaluation_bundle"] = os.path.relpath(bundle, context.PROJECT_ROOT)
        if args.output_root and ref.is_file():
            write_json(
                context.RESULT_DIR / "inference_output.json",
                {
                    "state": "completed",
                    "task": "classification",
                    "model": context.MODEL_DIR.name,
                    "bundles": [str(bundle.relative_to(context.RESULT_DIR))],
                },
            )
        record.update(state="passed" if args.evaluate else "inferred", exit_code=0)
        return 0
    except BaseException as error:
        with (directory / "stdout.log").open("a") as log:
            traceback.print_exc(file=log)
        record.update(
            state="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            error=str(error),
            exit_code=1,
        )
        raise
    finally:
        execution = directory / "execution.json"
        if execution.is_file():
            record["execution"] = json.loads(execution.read_text())
        record["finished_at"] = datetime.datetime.now().astimezone().isoformat()
        write_json(status, record)
