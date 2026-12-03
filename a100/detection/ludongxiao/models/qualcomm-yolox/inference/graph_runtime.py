"""Evaluate the pinned Qualcomm float YOLOX ONNX graph with device tensors.

All original nodes, FP32 weights and output decoding are preserved. Static
shape, axis and slicing constants are parsed at construction; forward has no
host transfers, NumPy calculations or explicit CPU execution fallback.
"""
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
import torch
from torch import nn
from torch.nn import functional as F


MODEL_SHA256 = '4b2ed609fe0149b98e13ac0540a45dd295ff27c2e875cd72737819e59a665a19'
DATA_SHA256 = 'ad547cab56fc4945295bea8e583f463af6f7b395f2c7de44284effcff774f40c'
MODEL_BYTES = 836875
DATA_BYTES = 35936000
OP_COUNTS = {
    'Mul': 78, 'Slice': 4, 'Concat': 20, 'Conv': 83, 'Sigmoid': 80,
    'Add': 9, 'MaxPool': 3, 'Resize': 2, 'Reshape': 6, 'Transpose': 2,
    'Split': 2, 'Exp': 1, 'Sub': 1, 'ReduceMax': 1, 'ArgMax': 1,
    'Squeeze': 1, 'Cast': 1,
}


def _digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def _text(value):
    return value.decode('utf-8') if isinstance(value, bytes) else value


def _shape(value):
    return [dim.dim_value if dim.HasField('dim_value') else None
            for dim in value.type.tensor_type.shape.dim]


class QualcommYOLOXONNX(nn.Module):
    """The original 295-node, 190-initializer Qualcomm FP32 export.

    Input is the publisher's RGB FP32 ``image`` [1,3,640,640] in [0,1].
    Forward returns ``boxes`` [1,8400,4], ``scores`` [1,8400], and
    ``class_idx`` uint8 [1,8400]. Native graph decoding and objectness/class
    score multiplication remain inside forward; no NMS is introduced here.
    """

    def __init__(self, filename):
        super().__init__()
        filename = Path(filename).resolve(strict=True)
        data_file = filename.parent / 'yolox.data'
        if (filename.stat().st_size != MODEL_BYTES or _digest(filename) != MODEL_SHA256
                or not data_file.is_file() or data_file.stat().st_size != DATA_BYTES
                or _digest(data_file) != DATA_SHA256):
            raise ValueError('The original Qualcomm ONNX graph or external weights differ')
        model = onnx.load(filename, load_external_data=False)
        if model.ir_version != 10 or [(item.domain, item.version) for item in model.opset_import] != [('', 21)]:
            raise ValueError('Expected the original IR10/opset21 graph')
        inputs, outputs = model.graph.input, model.graph.output
        if (len(inputs) != 1 or inputs[0].name != 'image'
                or _shape(inputs[0]) != [1, 3, 640, 640]
                or inputs[0].type.tensor_type.elem_type != onnx.TensorProto.FLOAT):
            raise ValueError('Unexpected original graph input')
        expected_outputs = {
            'boxes': ([1, 8400, 4], onnx.TensorProto.FLOAT),
            'scores': ([1, 8400], onnx.TensorProto.FLOAT),
            'class_idx': ([1, 8400], onnx.TensorProto.UINT8),
        }
        if len(outputs) != 3 or {item.name for item in outputs} != expected_outputs.keys():
            raise ValueError('Unexpected original graph outputs')
        for item in outputs:
            expected_shape, expected_dtype = expected_outputs[item.name]
            if _shape(item) != expected_shape or item.type.tensor_type.elem_type != expected_dtype:
                raise ValueError(f'Unexpected original graph output: {item.name}')
        self.input_name = inputs[0].name
        self.output_names = tuple(item.name for item in outputs)

        external_ranges = []
        for initializer in model.graph.initializer:
            if initializer.external_data:
                fields = {item.key: item.value for item in initializer.external_data}
                if (fields.get('location') != 'yolox.data'
                        or set(fields) != {'location', 'offset', 'length'}):
                    raise ValueError('Unexpected or external-path ONNX tensor reference')
                location = Path(fields['location'])
                resolved = (filename.parent / location).resolve(strict=True)
                if (location.is_absolute() or resolved != data_file.resolve(strict=True)
                        or not resolved.is_relative_to(filename.parent)):
                    raise ValueError('External initializer escapes the original graph directory')
                offset, length = int(fields['offset']), int(fields['length'])
                if offset < 0 or length <= 0 or offset + length > DATA_BYTES:
                    raise ValueError('External initializer byte range is invalid')
                external_ranges.append(dict(name=initializer.name, offset=offset, length=length))
        if len(external_ranges) != 102:
            raise ValueError('Unexpected original external-initializer count')
        # Validate all original references before allowing ONNX to resolve data.
        onnx.external_data_helper.load_external_data_for_model(model, str(filename.parent))
        onnx.checker.check_model(model)
        counts = dict(Counter(node.op_type for node in model.graph.node))
        if len(model.graph.node) != 295 or len(model.graph.initializer) != 190 or counts != OP_COUNTS:
            raise ValueError('The pinned original graph structure differs')

        self.constant_names, arrays = {}, {}
        for index, initializer in enumerate(model.graph.initializer):
            array = numpy_helper.to_array(initializer).copy()
            if array.dtype not in (np.dtype('float32'), np.dtype('int64')):
                raise ValueError(f'Unexpected original initializer dtype: {array.dtype}')
            name = f'initializer_{index:03d}'
            self.register_buffer(name, torch.from_numpy(array))
            self.constant_names[initializer.name] = name
            arrays[initializer.name] = array
        dtype_counts = dict(Counter(str(array.dtype) for array in arrays.values()))
        if dtype_counts != {'float32': 171, 'int64': 19}:
            raise ValueError('Unexpected original initializer dtype counts')

        def constant(name):
            if name not in arrays:
                raise ValueError(f'Expected an original static initializer: {name}')
            return arrays[name]

        self.plan = []
        for node in model.graph.node:
            if node.domain not in ('', 'ai.onnx') or node.op_type not in OP_COUNTS:
                raise ValueError(f'Unsupported original graph node: {node.domain}:{node.op_type}')
            attrs = {item.name: helper.get_attribute_value(item) for item in node.attribute}
            kind = node.op_type
            if kind == 'Conv':
                if _text(attrs.get('auto_pad', b'NOTSET')) != 'NOTSET' or attrs.get('group', 1) != 1:
                    raise ValueError('Unexpected original Conv semantics')
                attrs['strides'] = tuple(attrs.get('strides', (1, 1)))
                attrs['dilations'] = tuple(attrs.get('dilations', (1, 1)))
                attrs['pads'] = tuple(attrs.get('pads', (0, 0, 0, 0)))
            elif kind == 'MaxPool':
                if _text(attrs.get('auto_pad', b'NOTSET')) != 'NOTSET' or attrs.get('storage_order', 0):
                    raise ValueError('Unexpected original MaxPool semantics')
                attrs['kernel_shape'] = tuple(attrs['kernel_shape'])
                attrs['strides'] = tuple(attrs.get('strides', attrs['kernel_shape']))
                attrs['dilations'] = tuple(attrs.get('dilations', (1, 1)))
                attrs['pads'] = tuple(attrs.get('pads', (0, 0, 0, 0)))
            elif kind == 'Slice':
                starts = tuple(int(value) for value in constant(node.input[1]).reshape(-1))
                ends = tuple(int(value) for value in constant(node.input[2]).reshape(-1))
                axes = (tuple(int(value) for value in constant(node.input[3]).reshape(-1))
                        if len(node.input) > 3 and node.input[3] else tuple(range(len(starts))))
                steps = (tuple(int(value) for value in constant(node.input[4]).reshape(-1))
                         if len(node.input) > 4 and node.input[4] else (1,) * len(starts))
                if (not len(starts) == len(ends) == len(axes) == len(steps)
                        or len(set(axes)) != len(axes) or any(value <= 0 for value in steps)
                        or any(value < 0 for value in (*starts, *ends))):
                    raise ValueError('Unexpected original static positive-step Slice')
                attrs['static_slices'] = tuple(zip(axes, starts, ends, steps))
            elif kind == 'Resize':
                if (_text(attrs.get('mode', b'nearest')) != 'nearest'
                        or _text(attrs.get('coordinate_transformation_mode', b'half_pixel')) != 'asymmetric'
                        or _text(attrs.get('nearest_mode', b'round_prefer_floor')) != 'floor'
                        or attrs.get('antialias', 0) or attrs.get('exclude_outside', 0)
                        or _text(attrs.get('keep_aspect_ratio_policy', b'stretch')) != 'stretch'
                        or len(node.input) != 3 or node.input[1]):
                    raise ValueError('Unexpected original Resize semantics')
                if constant(node.input[2]).reshape(-1).tolist() != [1.0, 1.0, 2.0, 2.0]:
                    raise ValueError('Expected the original nearest-neighbor 2x resize')
                attrs['static_scale_factor'] = (2.0, 2.0)
            elif kind == 'Reshape':
                attrs['static_shape'] = tuple(int(value) for value in constant(node.input[1]).reshape(-1))
                if attrs.get('allowzero', 0) not in (0, 1) or any(value <= 0 for value in attrs['static_shape']):
                    raise ValueError('Expected the original fixed positive reshape sizes')
            elif kind == 'Split':
                attrs['static_split_sizes'] = tuple(int(value) for value in constant(node.input[1]).reshape(-1))
            elif kind in ('ReduceMax', 'Squeeze'):
                attrs['static_axes'] = (tuple(int(value) for value in constant(node.input[1]).reshape(-1))
                                        if len(node.input) > 1 and node.input[1] else ())
            elif kind == 'ArgMax':
                if attrs.get('select_last_index', 0) not in (0, 1):
                    raise ValueError('Unexpected original ArgMax tie selection')
            elif kind == 'Cast':
                if attrs['to'] != onnx.TensorProto.UINT8:
                    raise ValueError('Expected original class-index uint8 conversion')
            if kind != 'Split' and len(node.output) != 1:
                raise ValueError('Unexpected original node output count')
            self.plan.append((kind, tuple(node.input), tuple(node.output), attrs))

        self.use_counts = dict(Counter(name for _, names, _, _ in self.plan for name in names if name))
        self.available_names = {self.input_name, *self.constant_names,
                                *(name for _, _, names, _ in self.plan for name in names)}
        self.graph_summary = dict(
            model_sha256=MODEL_SHA256, external_data_sha256=DATA_SHA256,
            model_bytes=MODEL_BYTES, external_data_bytes=DATA_BYTES,
            nodes=295, initializers=190, external_data_initializers=102,
            initializer_dtype_counts=dtype_counts, op_counts=counts, opset=21, ir_version=10,
            input_name=self.input_name, input_shape=[1, 3, 640, 640], input_dtype='float32',
            outputs={item.name: dict(shape=_shape(item), dtype='uint8' if item.name == 'class_idx' else 'float32')
                     for item in outputs},
            producer_name=model.producer_name, producer_version=model.producer_version,
            metadata={item.key: item.value for item in model.metadata_props},
            execution='Original ONNX node order and initializer tensors evaluated using PyTorch on the input device; no runtime CPU fallback',
            static_shape_parameters='Preparsed at load: Slice/Resize/Reshape/Split/ReduceMax/Squeeze',
            argmax_tie_rule='Original select_last_index=0 chooses the lowest original class index on ties',
            outputs_decoding='Original graph converts center-size predictions to xyxy boxes; best class sigmoid multiplied by objectness sigmoid; uint8 class index; no NMS',
            floating_initializer_elements=sum(array.size for array in arrays.values() if array.dtype.kind == 'f'),
        )

    def _execute(self, image, requested):
        if image.shape != (1, 3, 640, 640) or image.dtype != torch.float32:
            raise ValueError('Expected original FP32 NCHW image [1,3,640,640]')
        if image.device != next(self.buffers()).device:
            raise ValueError('Input and original weights must share a device')
        if not set(requested) <= self.available_names:
            raise ValueError('Requested an unknown original graph value')
        retain = set(requested) | set(self.output_names)
        values, remaining = {self.input_name: image}, self.use_counts.copy()

        def resolve(name):
            return values[name] if name in values else getattr(self, self.constant_names[name])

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
                             stride=attrs['strides'], padding=padding, dilation=attrs['dilations'], groups=1)
            elif kind == 'Sigmoid':
                y = torch.sigmoid(x)
            elif kind == 'Mul':
                y = x * inputs[1]
            elif kind == 'Add':
                y = x + inputs[1]
            elif kind == 'Sub':
                y = x - inputs[1]
            elif kind == 'Exp':
                y = torch.exp(x)
            elif kind == 'Slice':
                slices = [slice(None)] * x.ndim
                for axis, start, end, step in attrs['static_slices']:
                    slices[axis % x.ndim] = slice(start, end, step)
                y = x[tuple(slices)]
            elif kind == 'Concat':
                y = torch.cat(inputs, dim=attrs['axis'])
            elif kind == 'MaxPool':
                top, left, bottom, right = attrs['pads']
                if top == bottom and left == right:
                    padding = (top, left)
                else:
                    x = F.pad(x, (left, right, top, bottom), value=float('-inf'))
                    padding = 0
                y = F.max_pool2d(x, attrs['kernel_shape'], stride=attrs['strides'], padding=padding,
                                 dilation=attrs['dilations'], ceil_mode=bool(attrs.get('ceil_mode', 0)))
            elif kind == 'Resize':
                y = F.interpolate(x, scale_factor=attrs['static_scale_factor'], mode='nearest', recompute_scale_factor=False)
            elif kind == 'Reshape':
                y = x.reshape(attrs['static_shape'])
            elif kind == 'Transpose':
                y = x.permute(*attrs.get('perm', tuple(reversed(range(x.ndim)))))
            elif kind == 'Split':
                y = torch.split(x, attrs['static_split_sizes'], dim=attrs.get('axis', 0))
            elif kind == 'ReduceMax':
                axes = attrs['static_axes']
                if not axes and attrs.get('noop_with_empty_axes', 0):
                    y = x
                else:
                    y = torch.amax(x, dim=axes or tuple(range(x.ndim)), keepdim=bool(attrs.get('keepdims', 1)))
            elif kind == 'ArgMax':
                axis, keepdims = attrs.get('axis', 0), bool(attrs.get('keepdims', 1))
                if attrs.get('select_last_index', 0):
                    y = x.shape[axis] - 1 - torch.argmax(torch.flip(x, [axis]), dim=axis, keepdim=keepdims)
                else:
                    y = torch.argmax(x, dim=axis, keepdim=keepdims)
            elif kind == 'Squeeze':
                axes = sorted((axis % x.ndim for axis in attrs['static_axes']), reverse=True)
                if not axes:
                    y = torch.squeeze(x)
                else:
                    y = x
                    for axis in axes:
                        if y.shape[axis] != 1:
                            raise ValueError('Original Squeeze axis is not a singleton')
                        y = y.squeeze(axis)
            elif kind == 'Cast':
                y = x.to(torch.uint8)
            else:
                raise AssertionError(f'Unimplemented statically checked operator: {kind}')
            produced = y if kind == 'Split' else (y,)
            if len(produced) != len(outputs):
                raise ValueError('The original graph output count changed')
            for name, tensor in zip(outputs, produced):
                if remaining.get(name, 0) or name in retain:
                    values[name] = tensor
            for name in names:
                if name:
                    remaining[name] -= 1
                    if remaining[name] == 0 and name not in retain:
                        values.pop(name, None)
        return {name: resolve(name) for name in self.output_names + tuple(requested)}

    def forward(self, image):
        return self._execute(image, ())

    def forward_with_intermediates(self, image, names):
        return self._execute(image, tuple(names))


# A concise alias for callers that use the family name rather than publisher.
YOLOXONNX = QualcommYOLOXONNX


def load_model(filename, device):
    return QualcommYOLOXONNX(filename).eval().to(device)
