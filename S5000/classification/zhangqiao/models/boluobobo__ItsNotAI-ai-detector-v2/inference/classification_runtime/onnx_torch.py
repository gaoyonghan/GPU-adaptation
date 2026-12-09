"""Convert the age/gender ONNX graph while preserving literal-zero Reshape semantics."""
from contextlib import contextmanager

import torch


class LiteralReshape(torch.nn.Module):
    def forward(self, values, shape):
        return values.reshape(tuple(shape.tolist()))


@contextmanager
def reshape_converter():
    from onnx2torch.node_converters import registry
    from onnx2torch.utils.common import OperationConverterResult, onnx_mapping_from_node

    key = registry.OperationDescription("", "Reshape", 14)
    native = registry._CONVERTER_REGISTRY[key]

    def convert_reshape(node, graph):
        if node.attributes.get("allowzero", 0):
            return OperationConverterResult(LiteralReshape(), onnx_mapping_from_node(node))
        return native(node, graph)

    registry._CONVERTER_REGISTRY[key] = convert_reshape
    try:
        yield
    finally:
        registry._CONVERTER_REGISTRY[key] = native


def convert_age_gender(path):
    from onnx2torch import convert

    with reshape_converter():
        return convert(str(path)).eval()
