"""One CLI parser shared by every mask model."""

import argparse
import json
import uuid
from pathlib import Path

from .batching import PROMPT_BATCH_BACKENDS
from .context import ModelContext


def parse_args(context, argv=None):
    parser = argparse.ArgumentParser(
        description="Model inference and prediction export; optional standalone scoring."
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument(
        "--max-samples", "--max-images", dest="max_samples", type=int, default=0
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--keep-work", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument(
        "--request",
        type=Path,
        help="JSON image/point/box/video request independent of benchmark GT",
    )
    args = parser.parse_args(argv)
    prompt_batch = context.spec["backend"] in PROMPT_BATCH_BACKENDS
    if not prompt_batch and args.batch_size is not None:
        parser.error(
            f"{context.spec['backend']} uses its native execution policy; omit --batch-size"
        )
    if prompt_batch and args.batch_size is None:
        args.batch_size = context.spec["batch_size"]
    if (args.batch_size is not None and args.batch_size < 1) or args.max_samples < 0:
        parser.error("Invalid batch or sample limit")
    if args.request and args.evaluate:
        parser.error(
            "A user request has no benchmark GT; use separate scoring with explicit annotations"
        )
    if args.request:
        args.request = context.paths.project_path(args.request)
    if args.work_dir:
        args.work_dir = context.paths.project_path(args.work_dir)
    args.output = (
        context.paths.project_path(args.output)
        if args.output
        else context.paths.RESULT_DIR
        / ("smoke_results.json" if args.max_samples else "results.json")
    )
    if not args.output.is_relative_to(context.paths.RESULT_DIR):
        parser.error("Output must belong to this model result directory")
    if args.max_samples and args.output == context.paths.RESULT_DIR / "results.json":
        parser.error("Limited runs cannot replace full results")
    args.run_id = uuid.uuid4().hex
    return args


def execute(context, args):
    if args.request:
        from .api import predict_request

        return predict_request(context, args, json.loads(args.request.read_text()))
    from .pipeline import run_benchmark

    return run_benchmark(context, args)


def main(model_dir, argv=None):
    context = ModelContext(model_dir)
    args = parse_args(context, argv)
    print(json.dumps(execute(context, args), ensure_ascii=False))
