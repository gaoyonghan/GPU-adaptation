"""Benchmark inference and export; scoring is an explicit optional step."""

import os
import uuid
from pathlib import Path

from .api import load_predictor
from .bundles import BundleWriter, score_bundle, write_json
from .data import iter_evaluation_samples
from .timing import save_forward_timing


def run_dataset_inference(
    context,
    *,
    device="cuda",
    batch_size=64,
    maximum=0,
    output=None,
    checkpoint=None,
    evaluate=False,
    run_id=None,
):
    from tqdm.auto import tqdm

    size = 64 if batch_size is None else batch_size
    if size <= 0 or maximum < 0:
        raise ValueError("Invalid batch size or sample limit")
    run_id = run_id or uuid.uuid4().hex
    if Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("Invalid run ID")
    if output is not None:
        output = context.project_path(output)
    if maximum and output is None:
        output = context.RESULT_DIR / "smoke_results.json"
    if maximum and output == context.RESULT_DIR / "results.json":
        raise ValueError("Limited inference cannot overwrite full results")
    with load_predictor(
        context, device=device, checkpoint=checkpoint, require_data=True
    ) as predictor:
        runtime = predictor.runtime
        total = (
            min(maximum, runtime.spec["data_spec"]["count"])
            if maximum
            else runtime.spec["data_spec"]["count"]
        )
        writer = BundleWriter(
            context.MODEL_DIR,
            runtime.spec,
            predictor.labels,
            sample_limit=maximum,
            run_id=run_id,
            paths=context,
        )
        execution = {
            "requested_device": device,
            "actual_device": str(predictor.device),
            "backend": predictor.backend,
            "batch_size": size,
            "sample_limit": maximum,
        }
        if predictor.session is not None:
            execution["onnx_providers"] = predictor.session.get_providers()
        if hasattr(predictor, "tf_device"):
            execution["tensorflow_device"] = predictor.tf_device
        write_json(context.RESULT_DIR / "runs" / run_id / "execution.json", execution)
        processed = 0

        def infer(items):
            predictions = predictor.predict_batch([item[1] for item in items])
            if len(predictions) != len(items):
                raise RuntimeError("Prediction count does not match input batch")
            for (sample_id, image, truth), prediction in zip(items, predictions):
                if prediction.get("pred_id") is None:
                    raise RuntimeError("Model did not return a classification label")
                writer.add(sample_id, prediction, truth, image)

        batch = []
        with tqdm(
            total=total, desc=runtime.spec["model_key"], unit="image"
        ) as progress:
            for item in iter_evaluation_samples(runtime, maximum):
                batch.append(item)
                if len(batch) >= size:
                    infer(batch)
                    processed += len(batch)
                    progress.update(len(batch))
                    batch.clear()
            if batch:
                infer(batch)
                processed += len(batch)
                progress.update(len(batch))
        if processed != total:
            raise RuntimeError(f"Incomplete inference: {processed}/{total}")
        package = writer.finish(total)
        seconds = predictor.forward_timing.seconds
        save_forward_timing(
            context.MODEL_DIR,
            seconds,
            processed,
            paths=context,
            run_id=run_id,
            publish_full=False,
        )
    if evaluate:
        result = score_bundle(
            context.MODEL_DIR, package, output, publish=True, paths=context
        )
        if not maximum and (
            output is None or output == context.RESULT_DIR / "results.json"
        ):
            save_forward_timing(
                context.MODEL_DIR,
                seconds,
                processed,
                paths=context,
                run_id=run_id,
                publish_full=True,
            )
        return result
    return {
        "state": "inferred",
        "bundle": os.path.relpath(package, context.PROJECT_ROOT),
        "actual_device": execution["actual_device"],
    }
