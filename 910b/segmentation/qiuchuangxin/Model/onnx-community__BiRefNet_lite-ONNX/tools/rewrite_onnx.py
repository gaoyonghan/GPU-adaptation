import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

source, target = map(Path, sys.argv[1:])
model = onnx.shape_inference.infer_shapes(onnx.load(source))
values = {value.name: value.type.tensor_type for value in model.graph.value_info}
nodes = []
for i, node in enumerate(model.graph.node):
    prefix = f"ascend_compat_{i}"
    def constant(name, value):
        name = prefix + name
        model.graph.initializer.append(numpy_helper.from_array(np.asarray(value), name))
        return name
    def add(op, inputs, suffix, **attrs):
        output = prefix + suffix
        nodes.append(helper.make_node(op, inputs, [output], **attrs))
        return output
    if node.op_type == "GatherND" and any(a.name == "batch_dims" and a.i == 2 for a in node.attribute):
        data, indices = node.input
        batch, groups, count, width = [dim.dim_value for dim in values[indices].shape.dim]
        if not all((batch, groups, count, width)):
            raise ValueError("GatherND rewrite requires static indices")
        coordinates = np.indices((batch, groups), dtype=np.int64).transpose(1, 2, 0)
        ids = np.broadcast_to(coordinates[:, :, None, :], (batch, groups, count, 2)).copy()
        packed = add("Concat", [constant("_batch", ids), indices], "_indices", axis=-1)
        nodes.append(helper.make_node("GatherND", [data, packed], node.output))
    elif node.domain == "com.microsoft" and node.op_type == "MultiHeadAttention":
        query, key, value, extra_bias, mask, bias = node.input
        heads = next(a.i for a in node.attribute if a.name == "num_heads")
        if extra_bias or mask or len(node.output) != 1 or set(a.name for a in node.attribute) != {"num_heads"}:
            raise ValueError("Unexpected fused attention signature")
        batch, length, channels = [dim.dim_value for dim in values[query].shape.dim]
        if not all((batch, length, channels)) or channels % heads:
            raise ValueError("Attention rewrite requires static query dimensions")
        depth = channels // heads
        shape = constant("_shape", np.array([batch, length, heads, depth], dtype=np.int64))
        q = add("Transpose", [add("Reshape", [query, shape], "_qr")], "_q", perm=[0,2,1,3])
        k = add("Transpose", [add("Reshape", [key, shape], "_kr")], "_k", perm=[0,2,3,1])
        v = add("Transpose", [add("Reshape", [value, shape], "_vr")], "_v", perm=[0,2,1,3])
        score = add("MatMul", [q,k], "_score")
        dtype = helper.tensor_dtype_to_np_dtype(values[query].elem_type)
        score = add("Mul", [score, constant("_scale", np.array(depth ** -0.5, dtype=dtype))], "_scaled")
        if bias:
            score = add("Add", [score, bias], "_bias")
        prob = add("Softmax", [score], "_prob", axis=-1)
        output = add("Transpose", [add("MatMul", [prob,v], "_out")], "_transpose", perm=[0,2,1,3])
        out_shape = constant("_out_shape", np.array([batch,length,channels], dtype=np.int64))
        nodes.append(helper.make_node("Reshape", [output,out_shape], node.output))
    else:
        nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(nodes)
if not any(node.domain == "com.microsoft" for node in nodes):
    opsets = [opset for opset in model.opset_import if opset.domain != "com.microsoft"]
    del model.opset_import[:]
    model.opset_import.extend(opsets)
onnx.save(model, target)
onnx.checker.check_model(str(target))
