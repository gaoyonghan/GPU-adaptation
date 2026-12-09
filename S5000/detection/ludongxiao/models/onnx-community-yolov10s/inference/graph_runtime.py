"""Execute the YOLOv10 ONNX graph with PyTorch tensors on the input device.

Uses the operator mappings from the S5000 YOLOv10m deployment.
"""

from collections import Counter
import math

import onnx
from onnx import helper, numpy_helper
import torch
from torch import nn
import torch.nn.functional as F


# Shape operands are read once when the graph is loaded.
STATIC_OPERANDS = {
    "Reshape": (1, "shape"), "Split": (1, "sizes"), "Unsqueeze": (1, "axes"),
    "Tile": (1, "repeats"), "Resize": (2, "scales"), "TopK": (1, "k"),
}


class YOLOv10Graph(nn.Module):
    def __init__(self, filename):
        super().__init__()
        model = onnx.load(filename)
        graph = model.graph
        self.input_name = graph.input[0].name
        self.output_name = graph.output[0].name

        self.initializers = {}
        arrays = {}
        for index, tensor in enumerate(graph.initializer):
            buffer_name = f"initializer_{index}"
            array = numpy_helper.to_array(tensor).copy()
            self.register_buffer(buffer_name, torch.from_numpy(array))
            self.initializers[tensor.name] = buffer_name
            arrays[tensor.name] = array

        self.nodes = []
        for node in graph.node:
            attrs = {item.name: helper.get_attribute_value(item) for item in node.attribute}
            if node.op_type in STATIC_OPERANDS:
                index, attribute = STATIC_OPERANDS[node.op_type]
                attrs[attribute] = tuple(arrays[node.input[index]].flatten().tolist())
            self.nodes.append((node.op_type, tuple(node.input), tuple(node.output), attrs))

        self.input_uses = Counter(name for _, inputs, _, _ in self.nodes for name in inputs if name)
        self.summary = {
            "opset": model.opset_import[0].version, "ir_version": model.ir_version,
            "nodes": len(self.nodes), "initializers": len(self.initializers),
            "op_counts": dict(Counter(node.op_type for node in graph.node)),
        }

    def forward(self, image):
        tensors = {name: getattr(self, buffer) for name, buffer in self.initializers.items()}
        tensors[self.input_name] = image
        remaining = self.input_uses.copy()
        for kind, input_names, output_names, attrs in self.nodes:
            inputs = [tensors[name] if name else None for name in input_names]
            result = run_operator(kind, inputs, attrs)
            outputs = result if kind in ("Split", "TopK") else (result,)
            tensors.update(zip(output_names, outputs))
            for name in input_names:
                if name:
                    remaining[name] -= 1
                    if remaining[name] == 0:
                        del tensors[name]
        return tensors[self.output_name]


def run_operator(kind, inputs, attrs):
    x = inputs[0]
    match kind:
        case "Conv":
            top, left, bottom, right = attrs.get("pads", (0, 0, 0, 0))
            padding = (top, left)
            if top != bottom or left != right:
                x = F.pad(x, (left, right, top, bottom))
                padding = 0
            bias = inputs[2] if len(inputs) == 3 else None
            return F.conv2d(
                x, inputs[1], bias, stride=tuple(attrs.get("strides", (1, 1))), padding=padding,
                dilation=tuple(attrs.get("dilations", (1, 1))), groups=attrs.get("group", 1),
            )
        case "Sigmoid":
            return x.sigmoid()
        case "Mul":
            return x * inputs[1]
        case "Add":
            return x + inputs[1]
        case "Sub":
            return x - inputs[1]
        case "Div":
            if x.is_floating_point():
                return x / inputs[1]
            return torch.div(x, inputs[1], rounding_mode="trunc")
        case "Mod":
            return torch.fmod(x, inputs[1]) if attrs.get("fmod", 0) else torch.remainder(x, inputs[1])
        case "Split":
            return torch.split(x, attrs["sizes"], dim=attrs.get("axis", 0))
        case "Concat":
            return torch.cat(inputs, dim=attrs["axis"])
        case "MaxPool":
            pads = attrs.get("pads", (0, 0, 0, 0))
            if any(pads):
                top, left, bottom, right = pads
                x = F.pad(x, (left, right, top, bottom), value=float("-inf"))
            kernel = tuple(attrs["kernel_shape"])
            return F.max_pool2d(
                x, kernel, stride=tuple(attrs.get("strides", kernel)),
                dilation=tuple(attrs.get("dilations", (1, 1))), ceil_mode=bool(attrs.get("ceil_mode", 0)),
            )
        case "Reshape":
            shape = tuple(x.shape[axis] if size == 0 else size for axis, size in enumerate(attrs["shape"]))
            return x.reshape(shape)
        case "Transpose":
            return x.permute(*attrs["perm"])
        case "MatMul":
            return torch.matmul(x, inputs[1])
        case "Softmax":
            return torch.softmax(x, dim=attrs.get("axis", -1))
        case "Resize":
            return F.interpolate(x, scale_factor=attrs["scales"][2:], mode="nearest")
        case "ReduceMax":
            return torch.amax(x, dim=tuple(attrs["axes"]), keepdim=bool(attrs.get("keepdims", 1)))
        case "TopK":
            axis, k = attrs.get("axis", -1), attrs["k"][0]
            # Stable descending sort keeps ONNX's lower-index order for equal scores.
            indices = torch.argsort(x, dim=axis, descending=True, stable=True).narrow(axis, 0, k)
            return torch.gather(x, axis, indices), indices
        case "Unsqueeze":
            rank = x.ndim + len(attrs["axes"])
            for axis in sorted(axis % rank for axis in attrs["axes"]):
                x = x.unsqueeze(axis)
            return x
        case "Tile":
            return x.repeat(attrs["repeats"])
        case "GatherElements":
            return torch.gather(x, attrs.get("axis", 0), inputs[1])
        case "Flatten":
            axis = attrs.get("axis", 1)
            return x.reshape(math.prod(x.shape[:axis]), math.prod(x.shape[axis:]))
        case "Cast":
            return x.to(torch.float32)
        case _:
            raise NotImplementedError(f"YOLOv10 ONNX operator: {kind}")
