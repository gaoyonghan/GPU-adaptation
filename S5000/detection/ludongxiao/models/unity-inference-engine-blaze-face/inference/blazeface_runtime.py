"""Execute the pinned Unity BlazeFace ONNX graph using PyTorch/MUSA tensors."""
from collections import Counter
from pathlib import Path
import hashlib
import numpy as np
import onnx
from onnx import helper, numpy_helper
import torch
from torch import nn
from torch.nn import functional as F

MODEL_SHA256 = '587fa34c93de9a523e691669d2405671d67faad86e595e9a63c6d3db401f18f4'


def torch_padding(pads):
    rank = len(pads)//2
    return tuple(value for axis in reversed(range(rank)) for value in (pads[axis], pads[axis+rank]))


class BlazeFaceONNX(nn.Module):
    """Original weights, node order, layouts and exact asymmetric padding."""
    def __init__(self, filename):
        super().__init__()
        filename = Path(filename)
        if hashlib.sha256(filename.read_bytes()).hexdigest() != MODEL_SHA256:
            raise ValueError('ONNX differs from the pinned Unity model.')
        model = onnx.load(filename, load_external_data=False)
        onnx.checker.check_model(model)
        self.model_sha256 = MODEL_SHA256
        self.input_name = model.graph.input[0].name
        self.output_names = [item.name for item in model.graph.output]
        self.constant_names = {}
        arrays = {}
        for index, item in enumerate(model.graph.initializer):
            if item.external_data:
                raise ValueError('Unexpected external ONNX initializer.')
            array = numpy_helper.to_array(item).copy()
            arrays[item.name] = array
            name = f'constant_{index}'
            self.register_buffer(name, torch.from_numpy(array))
            self.constant_names[item.name] = name
        self.plan = []
        allowed = {'Transpose','Conv','Relu','Add','Pad','MaxPool','Reshape','Concat'}
        for node in model.graph.node:
            if node.op_type not in allowed or len(node.output) != 1:
                raise ValueError('Unsupported original graph node: '+node.op_type)
            attrs = {a.name:helper.get_attribute_value(a) for a in node.attribute}
            if node.op_type == 'Pad':
                if attrs.get('mode', b'constant') != b'constant':
                    raise ValueError('Unexpected Pad mode.')
                attrs['torch_pads'] = torch_padding(arrays[node.input[1]].tolist())
                attrs['constant_value'] = float(arrays[node.input[2]]) if len(node.input)>2 and node.input[2] else 0.0
            if node.op_type == 'Reshape':
                attrs['shape'] = tuple(int(v) for v in arrays[node.input[1]].tolist())
            if node.op_type == 'Conv' and attrs.get('auto_pad',b'NOTSET') != b'NOTSET':
                raise ValueError('Unexpected Conv auto_pad.')
            self.plan.append((node.op_type, tuple(node.input), node.output[0], attrs))
        self.graph_summary = {'op_counts':dict(Counter(node.op_type for node in model.graph.node)),
                              'nodes':len(self.plan),'initializers':len(self.constant_names),
                              'input_shape':[1,128,128,3],
                              'outputs':{'regressors':[1,896,16],'classificators':[1,896,1]}}

    def forward(self, image):
        if image.shape != (1,128,128,3) or image.dtype != torch.float32:
            raise ValueError('Expected FP32 NHWC input [1,128,128,3].')
        values = {name:getattr(self, attr) for name,attr in self.constant_names.items()}
        values[self.input_name] = image
        for kind, inputs, output, attrs in self.plan:
            x = values[inputs[0]]
            if kind == 'Transpose':
                y = x.permute(*attrs['perm'])
            elif kind == 'Conv':
                top,left,bottom,right = attrs.get('pads',[0,0,0,0])
                if top==bottom and left==right:
                    padding = (top,left)
                else:
                    x = F.pad(x,(left,right,top,bottom),mode='constant',value=0)
                    padding = 0
                y = F.conv2d(x,values[inputs[1]],values[inputs[2]] if len(inputs)>2 and inputs[2] else None,
                             stride=tuple(attrs.get('strides',[1,1])),padding=padding,
                             dilation=tuple(attrs.get('dilations',[1,1])),groups=attrs.get('group',1))
            elif kind == 'Relu':
                y = F.relu(x)
            elif kind == 'Add':
                y = x+values[inputs[1]]
            elif kind == 'Pad':
                y = F.pad(x,attrs['torch_pads'],mode='constant',value=attrs['constant_value'])
            elif kind == 'MaxPool':
                pads = attrs.get('pads',[0,0,0,0])
                if any(pads):
                    x = F.pad(x,(pads[1],pads[3],pads[0],pads[2]),value=float('-inf'))
                y = F.max_pool2d(x,tuple(attrs['kernel_shape']),stride=tuple(attrs.get('strides',attrs['kernel_shape'])),
                                 padding=0,dilation=tuple(attrs.get('dilations',[1,1])),ceil_mode=bool(attrs.get('ceil_mode',0)))
            elif kind == 'Reshape':
                shape = tuple(x.shape[i] if value==0 else value for i,value in enumerate(attrs['shape']))
                y = x.reshape(shape)
            elif kind == 'Concat':
                y = torch.cat([values[name] for name in inputs],dim=attrs['axis'])
            values[output] = y
        return {name:values[name] for name in self.output_names}


def load_model(filename, device):
    return BlazeFaceONNX(filename).eval().to(device)
