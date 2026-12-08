#!/usr/bin/env python3
"""Build the Ascend910B2 OM from the original Unity YOLOv8n checkpoint."""
from pathlib import Path
import hashlib
import json
import subprocess
import tempfile

import onnx

WEIGHT = (
    Path(__file__).resolve().parents[2] /
    "weights/unity/inference-engine-yolo/models/yolov8n.onnx"
)


def main():
    source = WEIGHT.read_bytes()
    model = onnx.load_from_string(source)
    if [(op.domain, op.version) for op in model.opset_import] != [("", 19)]:
        raise ValueError("Expected the Unity YOLOv8n opset 19 export")
    # These are the standard operators used by this specific export. Split has
    # an explicit sizes input, Resize uses nearest-neighbor and Reshape uses
    # the default zero handling. Their opset 13 forms preserve these semantics.
    supported = {
        "Add", "Concat", "Constant", "Conv", "Div", "Gather", "MaxPool", "Mul",
        "Reshape", "Resize", "Shape", "Sigmoid", "Slice", "Softmax", "Split", "Sub",
        "Transpose",
    }
    for node in model.graph.node:
        if node.domain or node.op_type not in supported:
            raise ValueError(f"Unexpected operator: {node.domain}:{node.op_type}")
        attrs = {attr.name: attr for attr in node.attribute}
        if node.op_type == "Split" and (len(node.input) != 2 or not node.input[1] or "num_outputs" in attrs):
            raise ValueError("Expected Split with explicit sizes and no num_outputs")
        if node.op_type == "Resize" and (
            "mode" not in attrs or attrs["mode"].s != b"nearest"
            or {"antialias", "axes", "keep_aspect_ratio_policy"} & attrs.keys()
        ):
            raise ValueError("Expected the original nearest-neighbor Resize")
        if node.op_type == "Reshape" and "allowzero" in attrs:
            if attrs["allowzero"].i != 0:
                raise ValueError("Expected default Reshape zero handling")
            node.attribute.remove(attrs["allowzero"])

    model.opset_import[0].version = 13
    onnx.checker.check_model(model, full_check=True)
    metadata = {entry.key: entry.value for entry in model.metadata_props}
    target = WEIGHT.with_suffix(".ascend910b2.om")
    with tempfile.TemporaryDirectory(prefix=".unity-atc-", dir=target.parent) as temp:
        work = Path(temp)
        onnx.save(model, work / "unity13.onnx")
        subprocess.run(
            ["atc", "--model=unity13.onnx", "--framework=5",
             "--output=unity13", "--soc_version=Ascend910B2"],
            cwd=work, check=True,
        )
        artifact = work / "unity13.om"
        manifest = {
            "onnx_sha256": hashlib.sha256(source).hexdigest(),
            "om_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            "metadata": metadata,
        }
        prepared_manifest = work / "unity13.json"
        prepared_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
        artifact.replace(target)
        prepared_manifest.replace(target.with_suffix(".json"))


if __name__ == "__main__":
    main()
