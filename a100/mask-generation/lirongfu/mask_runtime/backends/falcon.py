"""Run the fixed Falcon prediction script; scoring stays outside the backend."""

from ..files import atomic_json


def run_falcon(runtime, args, metric):
    context = runtime.context
    records = runtime.result / "predictions.jsonl"
    completion = runtime.result / "inference_complete.json"
    expected = (
        min(args.max_samples, context.spec["count"])
        if args.max_samples
        else context.spec["count"]
    )
    if not completion.exists():
        from contextlib import ExitStack

        from ..falcon_predict import FalconPredictor, load_samples

        with ExitStack() as imports:
            predictor = FalconPredictor(runtime, imports)
            predictor.samples(
                load_samples(runtime.data["PBench"], args.max_samples), records
            )
        actual = sum((1 for _ in metric.jsonl_records(records, expected)))
        atomic_json(completion, {"samples": actual})
    runtime.expected_timing_count = expected
    return metric.captured_falcon_records(records, expected)
