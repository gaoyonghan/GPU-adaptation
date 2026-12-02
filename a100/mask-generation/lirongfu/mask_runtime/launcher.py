"""Capture a model's stdout and state without managing its Python environment."""

import contextlib
import datetime
import json
import os
import sys
import traceback

from .batching import batching_description
from .cli import execute, parse_args
from .context import ModelContext
from .files import atomic_json


class Tee:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, text):
        self.terminal.write(text)
        self.log.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        return False


def main(model_dir, argv=None):
    context = ModelContext(model_dir)
    args = parse_args(context, argv)
    if args.check:
        print(json.dumps(execute(context, args)))
        return 0
    run = context.paths.RESULT_DIR / "runs" / args.run_id
    run.mkdir(parents=True, exist_ok=False)
    status = {
        "model": context.spec["key"],
        "state": "running",
        "started_at": datetime.datetime.now().astimezone().isoformat(),
        "requested_device": args.device,
        "configuration": context.spec,
        "batching": batching_description(context.spec, args),
        "sample_limit": args.max_samples,
        "request": os.path.relpath(args.request, context.paths.PROJECT_ROOT)
        if args.request
        else None,
        "python": sys.version.split()[0],
        "log": "stdout.log",
    }
    atomic_json(run / "status.json", status)
    atomic_json(
        run / "execution_config.json",
        {
            "model": context.spec,
            "device": args.device,
            "batching": status["batching"],
            "sample_limit": args.max_samples,
        },
    )
    # Some original subprocess scripts read these request-scoped identifiers.
    # Derive them only for the child invocation in Runtime.python, not globals.
    with (run / "stdout.log").open("x") as log:
        try:
            with (
                contextlib.redirect_stdout(Tee(sys.stdout, log)),
                contextlib.redirect_stderr(Tee(sys.stderr, log)),
            ):
                result = execute(context, args)
                print(json.dumps(result, ensure_ascii=False))
            status.update(
                state="passed" if args.evaluate else "inferred",
                actual_device=args.device,
                exit_code=0,
            )
        except BaseException as error:
            traceback.print_exc(file=log)
            traceback.print_exc()
            status.update(
                state="interrupted"
                if isinstance(error, KeyboardInterrupt)
                else "failed",
                error=str(error),
                exit_code=1,
            )
        status["finished_at"] = datetime.datetime.now().astimezone().isoformat()
        atomic_json(run / "status.json", status)
    return status["exit_code"]
