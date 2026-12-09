#!/usr/bin/env python3
"""Fixed COCO bbox scoring. No model-specific branches or inference."""
from pathlib import Path

from detection import POLICY, digest, evaluate_coco_data, validate_annotation, write
from scoring_common import COCO_SCHEMA, check_bbox_scope, cli, load_inputs


def evaluate(bundle):
    annotation, predictions, protocol = load_inputs(bundle, COCO_SCHEMA, POLICY)
    ids = check_bbox_scope(annotation, predictions, protocol, validate_annotation)
    evaluator_protocol = dict(
        protocol,
        image_ids=sorted(ids["images"]),
        category_ids=sorted(ids["categories"]),
        empty_prediction_image_ids=sorted(
            ids["images"] - {row["image_id"] for row in predictions}
        ),
        content_sha256=dict(
            annotations=digest(annotation), predictions=digest(predictions)
        ),
    )
    # Reuse the same COCO computation as the verified historical entry point.
    result = evaluate_coco_data(bundle, annotation, predictions, evaluator_protocol)
    result.update(
        input_sha256=protocol["artifact_sha256"],
        protocol_sha256=digest(protocol),
        new_metric_policy=protocol.get("new_metric_policy", False),
    )
    write(Path(bundle) / "metrics.json", result)
    return result


if __name__ == "__main__":
    cli(evaluate, __doc__)
