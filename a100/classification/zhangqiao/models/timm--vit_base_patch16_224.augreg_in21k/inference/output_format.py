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


BUNDLES = ("global-21843", "restricted-999")

def _protocols(output):
    output=Path(output)
    protocols=[]
    identity=None
    for name in BUNDLES:
        annotation,_,protocol=load_bundle(output/name)
        ids={r["sample_id"] for r in annotation["samples"]}
        require(identity is None or identity==ids,"Two evaluation views must score the same sample identities")
        identity=ids
        require(protocol.get("selection")==protocols[0].get("selection") if protocols else True,
                "Evaluation views have different selection metadata")
        require(protocol["source"]["ground_truth"]==protocols[0]["source"]["ground_truth"] if protocols else True,
                "Evaluation views have different GT sources")
        protocols.append(protocol)
    require(len(read(output/BUNDLES[0]/"annotations.json")["categories"])==21843,"Expected global 21843 classes")
    require(len(read(output/BUNDLES[1]/"annotations.json")["categories"])==999,"Expected restricted 999 classes")
    mapping_hash=file_hash(output/"class_mapping.json")
    require(all(p["conversion"]["mapping_sha256"]==mapping_hash for p in protocols),"Class mapping changed")
    return protocols

def complete_manifest(output,origin,inference_executed):
    output=Path(output)
    protocols=_protocols(output)
    selected=protocols[0]["selection"]
    manifest={"state":"completed","task":"classification","bundles":list(BUNDLES),
        "phase":selected["phase"],"model":protocols[0]["model"],
        "completed_images":selected["inferred_images"],"scored_images_per_bundle":selected["scored_images"],
        "excluded_images":selected["excluded_images"],"unmapped_synsets":selected["unmapped_synsets"],
        "origin":origin,"inference_executed_in_this_command":inference_executed}
    write(output/"inference_output.json",manifest)
    return manifest

def validate_run(output):
    output=Path(output)
    manifest=read(output/"inference_output.json")
    require(manifest.get("state")=="completed" and manifest.get("task")=="classification","Run is not completed")
    require(manifest.get("bundles")==list(BUNDLES),"Unexpected or missing evaluation bundle")
    protocols=_protocols(output)
    require(all(p["prediction_count"]==manifest["scored_images_per_bundle"] for p in protocols),"Run/bundle count mismatch")
    return manifest
