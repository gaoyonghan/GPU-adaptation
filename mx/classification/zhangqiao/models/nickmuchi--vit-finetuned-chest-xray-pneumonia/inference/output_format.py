"""Model-local standard-output conversion; scoring stays in task evaluate.py."""
from pathlib import Path
from evaluate import (SCHEMA,POLICY,require,read,write,file_hash,validate_annotation,
                      validate_predictions,load_bundle)

def publish(output, annotation, predictions, metadata):
    import tempfile
    import shutil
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
                        artifact_sha256={n: file_hash(temporary / n) for n in ("annotations.json", "predictions.json")})
        write(temporary / "protocol.json", protocol)
        temporary.rename(output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return protocol

def complete_manifest(output,origin,inference_executed):
    output=Path(output)
    _,_,protocol=load_bundle(output)
    phase=protocol.get("selection",{}).get("phase","full")
    manifest={"state":"completed","task":"classification","bundles":["."],
              "phase":phase,"model":protocol.get("model"),"completed_images":protocol["prediction_count"],
              "origin":origin,"inference_executed_in_this_command":inference_executed}
    write(output/"inference_output.json",manifest)
    return manifest
