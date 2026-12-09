#!/usr/bin/env python3
"""Fixed official LVIS bbox scoring, maxDets=300. No model dispatch."""
import copy
import importlib
from pathlib import Path
import sys
import types

from detection import file_hash, write
from scoring_common import (
    LVIS_SCHEMA, LVIS_POLICY, check_bbox_scope, cli, load_inputs,
    result_header, validate_lvis,
)


def load_lvis(source):
    # Import unchanged upstream computation without optional LVISVis (OpenCV).
    saved = {
        key: value for key, value in sys.modules.items()
        if key == "lvis" or key.startswith("lvis.")
    }
    for name in saved:
        del sys.modules[name]
    package = types.ModuleType("lvis")
    package.__path__ = [str(source / "lvis")]
    sys.modules["lvis"] = package
    try:
        return (
            importlib.import_module("lvis.lvis").LVIS,
            importlib.import_module("lvis.results").LVISResults,
            importlib.import_module("lvis.eval").LVISEval,
        )
    finally:
        for name in list(sys.modules):
            if name == "lvis" or name.startswith("lvis."):
                del sys.modules[name]
        sys.modules.update(saved)


def evaluate(bundle):
    import numpy as np

    annotation, predictions, protocol = load_inputs(bundle, LVIS_SCHEMA, LVIS_POLICY)
    ids = check_bbox_scope(annotation, predictions, protocol, validate_lvis)
    source = Path(__file__).resolve().parents[3] / (
        "assets/workspace/official_sources/object_detection/yoloe/third_party/lvis-api"
    )
    LVIS, LVISResults, LVISEval = load_lvis(source)
    if "float" not in np.__dict__:
        np.float = float  # upstream NumPy compatibility; no metric change
    ground_truth = LVIS(str(Path(bundle) / "annotations.json"))
    if predictions:
        detections = LVISResults(ground_truth, copy.deepcopy(predictions), max_dets=300)
    else:
        # Upstream LVISResults indexes results[0]. Preserve an empty detection set.
        detections = LVISResults.__new__(LVISResults)
        detections.__dict__ = copy.deepcopy(ground_truth.__dict__)
        detections.dataset["annotations"] = []
        detections._create_index()
    evaluator = LVISEval(ground_truth, detections, "bbox")
    evaluator.params.img_ids = sorted(ids["images"])
    evaluator.params.cat_ids = sorted(ids["categories"])
    evaluator.run()
    metrics = {
        key: None if float(value) < 0 else float(value)
        for key, value in evaluator.get_results().items()
    }
    result = result_header(
        protocol, metrics,
        dict(
            name="lvis.LVISEval", numpy=np.__version__,
            source_sha256={
                name: file_hash(source / "lvis" / name)
                for name in ["eval.py", "results.py", "lvis.py"]
            },
        ),
        dict(
            images=len(ids["images"]), categories=len(ids["categories"]),
            predictions=len(predictions),
            empty_prediction_images=len(
                ids["images"] - {row["image_id"] for row in predictions}
            ),
        ),
    )
    write(Path(bundle) / "metrics.json", result)
    return result


if __name__ == "__main__":
    cli(evaluate, __doc__)
