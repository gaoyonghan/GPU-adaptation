"""Prediction export and optional scoring, bound to one explicit model context."""

import importlib.util
import os

from .batching import batching_description
from .bundles import BundleWriter
from .journal import ForwardJournal


def export_predictions(runtime, args, records):
    context = runtime.context
    if runtime.timing_complete:
        ForwardJournal(runtime.forward_journal.path, context, args).publish(
            expected=runtime.expected_timing_count
        )
    spec = context.spec
    writer = BundleWriter(
        context.model_dir,
        "mask_generation",
        {
            "dataset": spec["dataset"],
            "backend": spec["backend"],
            "sample_limit": args.max_samples,
            "run_id": args.run_id,
            "batching": batching_description(spec, args),
            "metric": "miou",
            "aggregation": "existing-evaluate-record-groups",
            "matching": "paired-or-Hungarian-by-unit-kind",
            "both_empty_iou": 1.0,
        },
        paths=context.paths,
    )
    for record in records:
        writer.mask(record)
    protocol = writer.finish()
    if args.evaluate:
        loader = importlib.util.spec_from_file_location(
            "_mask_evaluator", context.paths.EVALUATOR
        )
        module = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(module)
        result = module.evaluate_coco(protocol.parent, args.output)
        if (
            runtime.timing_complete
            and not args.max_samples
            and args.output == context.paths.RESULT_DIR / "results.json"
        ):
            ForwardJournal(runtime.forward_journal.path, context, args).publish(
                expected=runtime.expected_timing_count, publish_full=True
            )
        return result
    return {
        "state": "inferred",
        "bundle": os.path.relpath(protocol.parent, context.paths.PROJECT_ROOT),
    }


def run_benchmark(context, args):
    from . import records
    from .backends import falcon, finegrain, gold, medical, points, video
    from .checkpoint import Runtime
    from .device import validate_device

    validate_device(context.spec, args.device, full_benchmark=not args.max_samples)
    runners = {
        "sam_hf": points.run_points,
        "slim_onnx": points.run_points,
        "sam3_onnx": points.run_points,
        "video": video.run_video,
        "sam31": video.run_video,
        "sec": video.run_video,
        "finegrain": finegrain.run_finegrain,
        "medical": medical.run_medical,
        "gold": gold.run_gold,
        "falcon": falcon.run_falcon,
    }
    runtime = Runtime(args, context).unpack()
    try:
        if args.check:
            result = {
                "model": context.spec["key"],
                "weights": "hash-verified",
                "datasets": runtime.metadata["datasets"],
            }
        else:
            prediction_records = runners[context.spec["backend"]](
                runtime, args, records
            )
            result = export_predictions(runtime, args, prediction_records)
    except BaseException:
        print(f"Incomplete run; resume files retained at {runtime.work}", flush=True)
        raise
    else:
        runtime.cleanup()
        return result
    finally:
        runtime.forward_timing.close()
