"""Model-owned result conversion; scoring uses the unchanged company evaluator."""
import json
import math
from pathlib import Path
import shutil
import tempfile
from evaluate import (SCHEMA, POLICY, require, write, file_hash,
                      validate_annotation, validate_predictions, load_bundle)


def publish(output, annotation, predictions, metadata):
    output = Path(output)
    require(not output.exists(), "output exists; use a new output directory")
    ids, categories = validate_annotation(annotation)
    require(validate_predictions(predictions, categories) == ids, "prediction/GT coverage mismatch")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
    try:
        write(temporary / "annotations.json", annotation)
        write(temporary / "predictions.json", predictions)
        protocol = dict(metadata, schema=SCHEMA, scoring_ready=True, evaluation=POLICY,
                        completed_sample_ids=sorted(ids), prediction_count=len(predictions),
                        artifact_sha256={name: file_hash(temporary / name)
                                         for name in ("annotations.json", "predictions.json")})
        write(temporary / "protocol.json", protocol)
        temporary.rename(output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return protocol


def complete_manifest(output, origin, inference_executed):
    output = Path(output)
    _, predictions, protocol = load_bundle(output)
    manifest_path = output / "inference_output.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    full = protocol.get("qualification") in ("full_validation", "full_test")
    manifest = dict(state="completed", task="classification", bundles=["."],
                    phase="full" if full else "smoke", model=protocol.get("model"),
                    completed_images=len(predictions),
                    origin=old.get("origin", origin) if not inference_executed else origin,
                    inference_executed_in_this_command=bool(inference_executed))
    write(manifest_path, manifest)
    execution = protocol["native_execution"][0]
    images, batch = execution["images"], execution["batch_size"]
    batches = execution.get("timed_batches", math.ceil(images / batch))
    warmup = execution.get("warmup_iterations")
    if warmup is None and (output / "status.json").exists():
        command = json.loads((output / "status.json").read_text()).get("command", [])
        if "--warmup" in command:
            warmup = int(command[command.index("--warmup") + 1])
    write(output / "forward_timing.json", dict(
        images=images, batch_size=batch, timed_batches=batches, warmup_iterations=warmup,
        total_forward_seconds=execution["forward_seconds"],
        mean_forward_ms_per_batch=execution["forward_seconds"] * 1000 / batches,
        amortized_forward_ms_per_image=execution["forward_seconds"] * 1000 / images,
        source="protocol.json/native_execution", scope="synchronized forward only",
        excludes=["warmup", "image loading", "preprocessing", "input transfer", "postprocessing", "scoring"],
        note="Per-image value is a batch-amortized time, not batch-size-1 latency."))
    return manifest
