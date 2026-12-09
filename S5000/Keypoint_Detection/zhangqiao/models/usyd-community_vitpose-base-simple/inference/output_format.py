"""Record a complete pose prediction bundle for downstream consumers."""

from common import file_hash, read, require, write


def complete_manifest(output, *, inference_executed):
    protocol = read(output / "protocol.json")
    require(
        protocol.get("task") == "coco_pose_gt_boxes"
        and protocol.get("state") == "completed",
        "Expected a complete COCO pose prediction bundle",
    )
    predictions = output / "predictions.json"
    require(
        file_hash(predictions) == protocol["predictions_sha256"],
        "Prediction hash mismatch",
    )
    count = len(read(predictions))
    require(
        count
        == protocol["timing"]["timed_instances"]
        == len(protocol["selected_annotation_ids"]),
        "Pose coverage mismatch",
    )
    manifest = {
        "state": "completed",
        "task": "pose",
        "bundles": ["."],
        "phase": "full" if len(protocol["image_ids"]) == 5000 else "smoke",
        "completed_items": count,
        "origin": "native_inference" if inference_executed else "prepared_existing",
        "inference_executed_in_this_command": inference_executed,
    }
    write(output / "inference_output.json", manifest)
    return manifest
