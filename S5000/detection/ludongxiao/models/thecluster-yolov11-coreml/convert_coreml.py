"""Translate the published YOLO11n Core ML detector to a PyTorch graph.

The Core ML program supplies all learned parameters and defines the FP16
operations. The separate Core ML NMS stage is applied by the benchmark.
"""
import argparse
from collections import Counter
import hashlib
import json
import operator
from pathlib import Path

import coremltools as ct
from coremltools.converters.mil.frontend.milproto.load import load
import numpy as np
import torch
import torch.fx
from torch import nn
from torch.nn import functional as F

BINARY_OPS = {"add": torch.add, "mul": torch.mul, "sub": torch.sub}


def read_detector(package):
    model = ct.models.MLModel(str(package), skip_model_load=True)
    pipeline = model.get_spec().pipeline.models
    detector, suppression = pipeline
    program = load(detector, detector.specificationVersion, model.weights_dir)
    return program.functions["main"], suppression.nonMaximumSuppression


def translate(function):
    module = nn.Module()
    graph = torch.fx.Graph()
    image, = function.inputs.values()
    values = {image.name: graph.placeholder(image.name)}

    def tensor(var):
        if var.name not in values:
            value = torch.from_numpy(np.array(var.val, copy=True))
            name = f"constant_{len(values)}"
            module.register_buffer(name, value)
            values[var.name] = graph.get_attr(name)
        return values[var.name]

    def symmetric_padding(padding):
        top, bottom, left, right = (int(value) for value in padding)
        assert top == bottom and left == right
        return top, left

    def emit(operation):
        args = operation.inputs
        kind = operation.op_type

        def scalar(name):
            return np.asarray(args[name].val).item()

        def integers(name):
            return tuple(int(v) for v in args[name].val)

        x = tensor(args["x"]) if "x" in args else None
        if kind in BINARY_OPS:
            return graph.call_function(BINARY_OPS[kind], (x, tensor(args["y"])))
        if kind == "cast":
            dtype = {"fp16": torch.float16, "fp32": torch.float32}[scalar("dtype")]
            return graph.call_method("to", (x,), {"dtype": dtype})
        if kind == "conv":
            assert scalar("pad_type") in {"valid", "custom"}
            bias = tensor(args["bias"]) if "bias" in args else None
            return graph.call_function(F.conv2d, (
                x, tensor(args["weight"]), bias, integers("strides"),
                symmetric_padding(integers("pad")), integers("dilations"), scalar("groups"),
            ))
        if kind == "silu":
            return graph.call_function(F.silu, (x,))
        if kind == "sigmoid":
            return graph.call_function(torch.sigmoid, (x,))
        if kind == "concat":
            assert not scalar("interleave")
            return graph.call_function(torch.cat, (tuple(tensor(v) for v in args["values"]), scalar("axis")))
        if kind == "split":
            return graph.call_function(torch.split, (x, integers("split_sizes"), scalar("axis")))
        if kind == "max_pool":
            return graph.call_function(F.max_pool2d, (
                x, integers("kernel_sizes"), integers("strides"), symmetric_padding(integers("pad")),
            ), {"ceil_mode": scalar("ceil_mode")})
        if kind == "reshape":
            return graph.call_method("reshape", (x, integers("shape")))
        if kind == "transpose":
            return graph.call_method("permute", (x, integers("perm")))
        if kind == "matmul":
            y = tensor(args["y"])
            if scalar("transpose_x"):
                x = graph.call_method("transpose", (x, -2, -1))
            if scalar("transpose_y"):
                y = graph.call_method("transpose", (y, -2, -1))
            return graph.call_function(torch.matmul, (x, y))
        if kind == "softmax":
            return graph.call_function(torch.softmax, (x, scalar("axis")))
        if kind == "upsample_nearest_neighbor":
            scale = scalar("scale_factor_height"), scalar("scale_factor_width")
            return graph.call_function(F.interpolate, (x,), {"scale_factor": scale, "mode": "nearest"})
        if kind == "slice_by_index":
            slices = tuple(
                start if squeeze else slice(start, None if until_end else stop)
                for start, stop, squeeze, until_end in zip(
                    integers("begin"), integers("end"), args["squeeze_mask"].val, args["end_mask"].val,
                )
            )
            return graph.call_function(operator.getitem, (x, slices))
        raise ValueError(f"Unsupported Core ML operation: {kind}")

    for operation in function.operations:
        if operation.op_type == "const":
            continue
        value = emit(operation)
        if len(operation.outputs) == 1:
            values[operation.outputs[0].name] = value
        else:
            for index, output in enumerate(operation.outputs):
                values[output.name] = graph.call_function(operator.getitem, (value, index))

    graph.output(tuple(values[var.name] for var in function.outputs))
    graph.lint()
    return torch.fx.GraphModule(module, graph).eval()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def convert(package, output):
    function, nms = read_detector(package)
    module = translate(function)
    image, = function.inputs.values()
    example = torch.zeros(tuple(image.shape), dtype=torch.float32)
    with torch.inference_mode():
        traced = torch.jit.trace(module, example, check_trace=False)
        confidence, coordinates = traced(example)
    assert confidence.shape == (8400, 80) and coordinates.shape == (8400, 4)
    traced.save(str(output))
    files = {str(path.relative_to(package)): sha256(path) for path in sorted(package.rglob("*")) if path.is_file()}
    descriptor = {
        "repository": "TheCluster/YOLOv11-CoreML",
        "revision": "d9c70cb96f21f12ef9c7443256877f23ffefd077",
        "bundle": package.name,
        "source_file_sha256": files,
        "converted_sha256": sha256(output),
        "input_shape": list(image.shape),
        "image_input": "RGB 0–255 float32; the original Core ML graph scales to 0–1",
        "coordinates": "normalized cxcywh",
        "graph_dtype": "float16",
        "operations": dict(Counter(op.op_type for op in function.operations)),
        "class_names": list(nms.stringClassLabels.vector),
        "coreml_nms": {"per_class": nms.pickTop.perClass, "iou": nms.iouThreshold,
                       "confidence": nms.confidenceThreshold},
    }
    output.with_suffix(".json").write_text(json.dumps(descriptor, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.package, args.output)
