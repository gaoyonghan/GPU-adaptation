"""Shared classification argument parsing; no model registry."""

import argparse
import json
import uuid
from pathlib import Path

from . import api
from .bundles import write_json
from .context import ModelContext
from .pipeline import run_dataset_inference
from .timing import save_forward_timing


def parser():
    p = argparse.ArgumentParser(
        description="Infer one image or the configured dataset; optionally score its exported package."
    )
    p.add_argument("--image", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument(
        "--max-images", "--max-samples", dest="max_samples", type=int, default=0
    )
    p.add_argument("--output", type=Path)
    p.add_argument("--output-root", type=Path, help="Separate S5000 results directory inside this model's result directory")
    p.add_argument("--evaluate", action="store_true")
    return p


def execute(context, args, run_id=None):
    run_id = run_id or uuid.uuid4().hex
    if args.max_samples < 0 or args.batch_size <= 0:
        raise ValueError("Invalid sample limit or batch size")
    if args.check:
        with api.open_checkpoint(context, args.checkpoint) as runtime:
            return runtime.verify()
    if args.image is not None:
        if args.evaluate:
            raise ValueError(
                "Single-image prediction has no ground truth; omit --evaluate"
            )
        with api.load_predictor(
            context, device=args.device, checkpoint=args.checkpoint
        ) as predictor:
            value = predictor.predict(context.project_path(args.image))
            save_forward_timing(
                context.MODEL_DIR,
                predictor.forward_timing.seconds,
                1,
                paths=context,
                run_id=run_id,
                publish_full=False,
            )
            write_json(
                context.RESULT_DIR / "runs" / run_id / "execution.json",
                {
                    "requested_device": args.device,
                    "actual_device": str(predictor.device),
                    "backend": predictor.backend,
                    "single_image": True,
                },
            )
            return value
    return run_dataset_inference(
        context,
        device=args.device,
        batch_size=args.batch_size,
        maximum=args.max_samples,
        output=args.output,
        checkpoint=args.checkpoint,
        evaluate=args.evaluate,
        run_id=run_id,
    )


def main(model_dir, argv=None):
    args = parser().parse_args(argv)
    value = execute(ModelContext.from_model_dir(model_dir, output_root=args.output_root), args)
    print(json.dumps(value, ensure_ascii=False, indent=2))
    return 0
