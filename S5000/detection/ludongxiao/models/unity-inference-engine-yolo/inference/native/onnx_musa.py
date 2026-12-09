"""Run the archived Unity YOLO11n FP16 ONNX graph on MUSA."""
import json
import time

import onnx
import torch
from onnx2torch import convert
from onnx2torch.node_converters.registry import OperationDescription, _CONVERTER_REGISTRY, get_converter


def load_graph(weight, device):
    # The graph uses the same attributes and data types as these earlier schemas.
    versions = {'Constant': (19, 13), 'Reshape': (19, 14), 'Resize': (19, 13),
                'Shape': (19, 15), 'Split': (18, 13)}
    for operator, (version, supported_version) in versions.items():
        descriptor = OperationDescription('', operator, version)
        _CONVERTER_REGISTRY[descriptor] = get_converter(operator, supported_version)
    graph = onnx.load(weight)
    metadata = {entry.key: entry.value for entry in graph.metadata_props}
    return convert(graph).to(device).eval(), metadata


class ForwardTiming:
    def __init__(self, device):
        self.device = device
        self.seconds = []

    def __call__(self, model, tensor):
        torch.musa.synchronize(self.device)
        start = time.perf_counter()
        result = model(tensor)
        torch.musa.synchronize(self.device)
        self.seconds.append(time.perf_counter() - start)
        return result

    def save(self, directory):
        payload = {'device': str(self.device), 'scope': 'Synchronized ONNX graph forward on MUSA',
                   'model_calls': len(self.seconds), 'model_call_seconds': sum(self.seconds),
                   'calls_seconds': self.seconds}
        (directory / 'timing.json').write_text(json.dumps(payload, indent=2) + '\n')
