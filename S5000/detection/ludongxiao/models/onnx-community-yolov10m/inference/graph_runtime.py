"""Execute the pinned publisher YOLOv10m ONNX graph with PyTorch tensors.

The original 422 nodes and 257 initializers are preserved. Floating-point
operations execute on the input device; there is no runtime CPU fallback.
Only static ONNX shape/axis/repeat constants are read on CPU at construction.
"""
from collections import Counter
import hashlib
import math
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
import torch
from torch import nn
from torch.nn import functional as F


MODEL_SHA256 = '89b526498a6d55f869a6ab52e3a2eb20ad45b3711c1f7de3dd9ca0b399dfd6d7'
SUPPORTED_OPS = {
    'Conv', 'Sigmoid', 'Mul', 'Split', 'Add', 'Concat', 'MaxPool',
    'Reshape', 'Transpose', 'MatMul', 'Softmax', 'Resize', 'Sub',
    'ReduceMax', 'TopK', 'Unsqueeze', 'Tile', 'GatherElements',
    'Flatten', 'Mod', 'Div', 'Cast',
}


def _text(value):
    return value.decode('utf-8') if isinstance(value, bytes) else value


def _shape(value):
    result = []
    for dim in value.type.tensor_type.shape.dim:
        result.append(dim.dim_value if dim.HasField('dim_value') else None)
    return result


class YOLOv10ONNX(nn.Module):
    """A graph interpreter for this exact fixed-input FP32 publisher artifact.

    ``forward`` returns the original ``output0`` tensor [1,300,6].
    ``forward_with_intermediates`` additionally exposes requested original node
    outputs for numerical validation; it is not used in measured inference.

    The two original TopK operators receive nonnegative FP32 sigmoid scores.
    The default implementation sorts exact integer keys made from FP32 bits
    and inverse indices. Distinct float values retain their exact order, while
    equal values select the lower original index as required by ONNX TopK.
    No epsilon is added to scores. ``stable_argsort`` is an equivalent device
    implementation available when a backend lacks int64 TopK or dtype-view.
    """

    def __init__(self, filename, topk_policy='float32_exact_integer_keys'):
        super().__init__()
        if topk_policy not in ('float32_exact_integer_keys', 'stable_argsort'):
            raise ValueError('TopK must preserve the ONNX lower-index tie rule')
        filename = Path(filename)
        digest = hashlib.sha256(filename.read_bytes()).hexdigest()
        if digest != MODEL_SHA256:
            raise ValueError('The ONNX file differs from the pinned publisher artifact')
        model = onnx.load(filename, load_external_data=False)
        onnx.checker.check_model(model)
        if [(item.domain, item.version) for item in model.opset_import] != [('', 13)]:
            raise ValueError('Expected the original ONNX opset 13 graph')
        if len(model.graph.input) != 1 or len(model.graph.output) != 1:
            raise ValueError('Unexpected graph inputs or outputs')
        self.input_name = model.graph.input[0].name
        self.output_name = model.graph.output[0].name
        if (self.input_name != 'images' or _shape(model.graph.input[0]) != [1, 3, 640, 640]
                or self.output_name != 'output0' or _shape(model.graph.output[0]) != [1, 300, 6]):
            raise ValueError('Unexpected YOLOv10 graph interface')
        self.topk_policy = topk_policy
        self.constant_names = {}
        arrays = {}
        for index, initializer in enumerate(model.graph.initializer):
            if initializer.external_data:
                raise ValueError('Unexpected external initializer')
            array = numpy_helper.to_array(initializer).copy()
            if array.dtype.kind == 'f' and array.dtype != np.float32:
                raise ValueError('The pinned graph must retain FP32 floating-point constants')
            buffer_name = f'initializer_{index:03d}'
            self.register_buffer(buffer_name, torch.from_numpy(array))
            self.constant_names[initializer.name] = buffer_name
            arrays[initializer.name] = array

        inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
        shapes = {value.name: _shape(value) for value in
                  [*inferred.graph.input, *inferred.graph.value_info, *inferred.graph.output]}

        def constant(name):
            if name not in arrays:
                raise ValueError(f'Expected a static initializer, found {name}')
            return arrays[name]

        self.plan = []
        for index, node in enumerate(model.graph.node):
            if node.domain not in ('', 'ai.onnx') or node.op_type not in SUPPORTED_OPS:
                raise ValueError(f'Unsupported original graph node: {node.domain}:{node.op_type}')
            attrs = {item.name: helper.get_attribute_value(item) for item in node.attribute}
            kind = node.op_type
            if kind == 'Conv':
                if _text(attrs.get('auto_pad', b'NOTSET')) != 'NOTSET':
                    raise ValueError('Unexpected Conv auto_pad')
                attrs['strides'] = tuple(attrs.get('strides', (1, 1)))
                attrs['dilations'] = tuple(attrs.get('dilations', (1, 1)))
                attrs['pads'] = tuple(attrs.get('pads', (0, 0, 0, 0)))
            elif kind == 'MaxPool':
                if _text(attrs.get('auto_pad', b'NOTSET')) != 'NOTSET' or attrs.get('storage_order', 0):
                    raise ValueError('Unexpected MaxPool padding/storage order')
                attrs['kernel_shape'] = tuple(attrs['kernel_shape'])
                attrs['strides'] = tuple(attrs.get('strides', attrs['kernel_shape']))
                attrs['dilations'] = tuple(attrs.get('dilations', (1, 1)))
                attrs['pads'] = tuple(attrs.get('pads', (0, 0, 0, 0)))
            elif kind == 'Reshape':
                attrs['static_shape'] = tuple(int(value) for value in constant(node.input[1]).reshape(-1))
                if attrs.get('allowzero', 0):
                    raise ValueError('Unexpected Reshape allowzero')
            elif kind == 'Split':
                attrs['split_sizes'] = tuple(int(value) for value in constant(node.input[1]).reshape(-1))
            elif kind == 'Unsqueeze':
                attrs['static_axes'] = tuple(int(value) for value in constant(node.input[1]).reshape(-1))
            elif kind == 'Tile':
                attrs['static_repeats'] = tuple(int(value) for value in constant(node.input[1]).reshape(-1))
            elif kind == 'Resize':
                if (_text(attrs.get('mode', b'nearest')) != 'nearest'
                        or _text(attrs.get('coordinate_transformation_mode', b'half_pixel')) != 'asymmetric'
                        or _text(attrs.get('nearest_mode', b'round_prefer_floor')) != 'floor'
                        or len(node.input) != 3 or node.input[1]):
                    raise ValueError('Unexpected original Resize semantics')
                scales = constant(node.input[2]).reshape(-1).tolist()
                if scales != [1.0, 1.0, 2.0, 2.0]:
                    raise ValueError('Expected the original nearest-neighbor 2x upsample')
                attrs['static_scale_factor'] = (2.0, 2.0)
            elif kind == 'TopK':
                attrs['static_k'] = int(constant(node.input[1]).reshape(-1)[0])
                if attrs.get('largest', 1) != 1 or attrs.get('sorted', 1) != 1:
                    raise ValueError('Unexpected original TopK direction/order')
                shape = shapes[node.input[0]]
                axis = attrs.get('axis', -1) % len(shape)
                width = shape[axis]
                if not isinstance(width, int) or width not in (8400, 24000) or attrs['static_k'] != 300:
                    raise ValueError(f'Unexpected original TopK shape: {shape}')
                attrs['static_width'] = width
                buffer_name = f'topk_reverse_index_{index}'
                index_shape = [1] * len(shape)
                index_shape[axis] = width
                self.register_buffer(buffer_name, torch.arange(width - 1, -1, -1, dtype=torch.int64).reshape(index_shape))
                attrs['index_buffer'] = buffer_name
            elif kind == 'ReduceMax':
                attrs['axes'] = tuple(attrs.get('axes', ()))
            elif kind == 'Cast' and attrs['to'] != onnx.TensorProto.FLOAT:
                raise ValueError('Unexpected Cast dtype in original graph')
            self.plan.append((kind, tuple(node.input), tuple(node.output), attrs))

        self.use_counts = dict(Counter(name for _, inputs, _, _ in self.plan for name in inputs if name))
        self.available_names = {self.input_name, *self.constant_names,
                                *(name for _, _, outputs, _ in self.plan for name in outputs)}
        counts = dict(Counter(node.op_type for node in model.graph.node))
        if len(self.plan) != 422 or len(self.constant_names) != 257 or set(counts) != SUPPORTED_OPS:
            raise ValueError('Unexpected pinned graph structure')
        self.graph_summary = dict(
            model_sha256=digest, nodes=len(self.plan), initializers=len(self.constant_names),
            op_counts=counts, opset=13, ir_version=model.ir_version,
            input_name=self.input_name, input_shape=[1, 3, 640, 640],
            output_name=self.output_name, output_shape=[1, 300, 6],
            producer_name=model.producer_name, producer_version=model.producer_version,
            metadata={item.key: item.value for item in model.metadata_props},
            execution='Original ONNX node order and initializer tensors evaluated using PyTorch on the input device; no runtime CPU fallback',
            topk_policy=topk_policy,
            topk_tie_rule='ONNX lower original index first; scores remain unmodified',
            static_shape_parameters='Preparsed at load: Reshape/Split/Unsqueeze/Tile/Resize/TopK',
            integer_division='truncate toward zero',
            integer_modulo='ONNX fmod=0; torch.remainder',
            floating_initializer_elements=sum(array.size for array in arrays.values() if array.dtype.kind == 'f'),
        )

    def _topk(self, x, attrs):
        axis, k = attrs.get('axis', -1), attrs['static_k']
        if x.dtype != torch.float32 or x.shape[axis] != attrs['static_width']:
            raise ValueError('Unexpected original TopK input dtype or shape')
        if self.topk_policy == 'float32_exact_integer_keys':
            # Both pinned TopK inputs are sigmoid probabilities (or their max).
            # For nonnegative FP32 values the signed int32 bit pattern is a
            # strictly increasing integer. The index term is < width, so it
            # cannot invert the order of any distinct floating-point values.
            bits = x.contiguous().view(torch.int32).to(torch.int64)
            keys = bits * attrs['static_width'] + getattr(self, attrs['index_buffer'])
            indices = torch.topk(keys, k, dim=axis, largest=True, sorted=True).indices
        else:
            indices = torch.argsort(x, dim=axis, descending=True, stable=True).narrow(axis, 0, k)
        return torch.gather(x, axis, indices), indices

    def _execute(self, image, requested):
        if image.shape != (1, 3, 640, 640) or image.dtype != torch.float32:
            raise ValueError('Expected original FP32 NCHW input [1,3,640,640]')
        if image.device != next(self.buffers()).device:
            raise ValueError('Input and original ONNX initializer buffers must share a device')
        if not set(requested) <= self.available_names:
            raise ValueError('Requested an unknown original graph value')
        retain = set(requested) | {self.output_name}
        values, remaining = {self.input_name: image}, self.use_counts.copy()

        def resolve(name):
            if name in values:
                return values[name]
            return getattr(self, self.constant_names[name])

        for kind, names, outputs, attrs in self.plan:
            inputs = [resolve(name) if name else None for name in names]
            x = inputs[0]
            if kind == 'Conv':
                top, left, bottom, right = attrs['pads']
                if top == bottom and left == right:
                    padding = (top, left)
                else:
                    x = F.pad(x, (left, right, top, bottom))
                    padding = 0
                y = F.conv2d(x, inputs[1], inputs[2] if len(inputs) > 2 else None,
                             stride=attrs['strides'], padding=padding, dilation=attrs['dilations'],
                             groups=attrs.get('group', 1))
            elif kind == 'Sigmoid':
                y = torch.sigmoid(x)
            elif kind == 'Mul':
                y = x * inputs[1]
            elif kind == 'Add':
                y = x + inputs[1]
            elif kind == 'Sub':
                y = x - inputs[1]
            elif kind == 'Div':
                y = x / inputs[1] if x.is_floating_point() else torch.div(x, inputs[1], rounding_mode='trunc')
            elif kind == 'Mod':
                y = torch.fmod(x, inputs[1]) if attrs.get('fmod', 0) else torch.remainder(x, inputs[1])
            elif kind == 'Split':
                y = torch.split(x, attrs['split_sizes'], dim=attrs.get('axis', 0))
            elif kind == 'Concat':
                y = torch.cat(inputs, dim=attrs['axis'])
            elif kind == 'MaxPool':
                top, left, bottom, right = attrs['pads']
                if any(attrs['pads']):
                    x = F.pad(x, (left, right, top, bottom), value=float('-inf'))
                y = F.max_pool2d(x, attrs['kernel_shape'], stride=attrs['strides'], padding=0,
                                 dilation=attrs['dilations'], ceil_mode=bool(attrs.get('ceil_mode', 0)))
            elif kind == 'Reshape':
                shape = tuple(x.shape[axis] if size == 0 else size
                              for axis, size in enumerate(attrs['static_shape']))
                y = x.reshape(shape)
            elif kind == 'Transpose':
                y = x.permute(*attrs.get('perm', tuple(reversed(range(x.ndim)))))
            elif kind == 'MatMul':
                y = torch.matmul(x, inputs[1])
            elif kind == 'Softmax':
                y = torch.softmax(x, dim=attrs.get('axis', -1))
            elif kind == 'Resize':
                y = F.interpolate(x, scale_factor=attrs['static_scale_factor'], mode='nearest', recompute_scale_factor=False)
            elif kind == 'ReduceMax':
                y = torch.amax(x, dim=attrs['axes'] or tuple(range(x.ndim)), keepdim=bool(attrs.get('keepdims', 1)))
            elif kind == 'TopK':
                y = self._topk(x, attrs)
            elif kind == 'Unsqueeze':
                rank = x.ndim + len(attrs['static_axes'])
                axes = sorted(axis if axis >= 0 else axis + rank for axis in attrs['static_axes'])
                y = x
                for axis in axes:
                    y = y.unsqueeze(axis)
            elif kind == 'Tile':
                y = x.repeat(attrs['static_repeats'])
            elif kind == 'GatherElements':
                y = torch.gather(x, attrs.get('axis', 0), inputs[1])
            elif kind == 'Flatten':
                axis = attrs.get('axis', 1)
                if axis < 0:
                    axis += x.ndim
                y = x.reshape(math.prod(x.shape[:axis]), math.prod(x.shape[axis:]))
            elif kind == 'Cast':
                y = x.to(torch.float32)
            else:
                raise AssertionError(f'Unimplemented statically validated node: {kind}')
            produced = y if kind in ('Split', 'TopK') else (y,)
            if len(produced) != len(outputs):
                raise ValueError('Original graph output count changed')
            for name, tensor in zip(outputs, produced):
                if remaining.get(name, 0) or name in retain:
                    values[name] = tensor
            for name in names:
                if name:
                    remaining[name] -= 1
                    if remaining[name] == 0 and name not in retain:
                        values.pop(name, None)
        return {name: resolve(name) for name in retain}

    def forward(self, image):
        return self._execute(image, ())[self.output_name]

    def forward_with_intermediates(self, image, names):
        return self._execute(image, tuple(names))


def load_model(filename, device, topk_policy='float32_exact_integer_keys'):
    return YOLOv10ONNX(filename, topk_policy=topk_policy).eval().to(device)
