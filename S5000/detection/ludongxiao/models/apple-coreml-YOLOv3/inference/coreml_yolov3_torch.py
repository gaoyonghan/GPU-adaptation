"""Execute Apple's published FP32 YOLOv3 graph with PyTorch, for batch one only.

The Core ML file is the sole source of weights, graph connections and decode
constants. This is a graph port, not Apple's unavailable Linux Core ML runtime.
Input is already scaled RGB float32 in [1, 3, 416, 416]; NMS is a separate stage.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import hashlib
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


MODEL_SHA256 = "7fea1f2b83b303e7fc6acf08c05a062793229de474587da336d8724e5bf16e38"
MODEL_BYTES = 248381690
HEAD_NAMES = ("layer0Boxes", "layer1Boxes", "layer2Boxes")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _weights(spec, shape):
    if spec.float16Value or spec.rawValue or spec.int8RawValue or spec.HasField("quantization"):
        raise ValueError("Only the published unquantized FP32 weight representation is supported.")
    values = np.asarray(spec.floatValue, dtype=np.float32)
    if values.size != math.prod(shape):
        raise ValueError(f"Weight length {values.size} does not match shape {shape}.")
    return torch.from_numpy(values.copy().reshape(shape))


def _borders(spec):
    amounts = list(spec.borderAmounts)
    if len(amounts) == 0:
        return (0, 0, 0, 0)
    if len(amounts) != 2:
        raise ValueError("Expected Core ML spatial border amounts for H and W.")
    vertical, horizontal = amounts
    return (int(horizontal.startEdgeSize), int(horizontal.endEdgeSize),
            int(vertical.startEdgeSize), int(vertical.endEdgeSize))


class _GraphOperation(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.kind = layer.WhichOneof("layer")
        self.name = layer.name
        p = getattr(layer, self.kind)
        kind = self.kind
        if kind == "convolution":
            if p.isDeconvolution:
                raise ValueError("Transposed convolution is not present in the supported model.")
            self.kernel = tuple(p.kernelSize)
            self.stride = tuple(p.stride or (1, 1))
            self.dilation = tuple(p.dilationFactor or (1, 1))
            self.groups = int(p.nGroups or 1)
            self.same = p.HasField("same")
            self.padding = _borders(p.valid.paddingAmounts) if p.HasField("valid") else (0, 0, 0, 0)
            if not self.same and not p.HasField("valid"):
                raise ValueError("Unsupported convolution padding specification.")
            self.register_buffer("weight", _weights(p.weights, (int(p.outputChannels), int(p.kernelChannels), *self.kernel)))
            self.register_buffer("bias", _weights(p.bias, (int(p.outputChannels),)) if p.hasBias else None)
        elif kind == "batchnorm":
            if p.computeMeanVar or p.instanceNormalization:
                raise ValueError("Expected fixed-statistics batch normalization.")
            self.epsilon = float(p.epsilon or 1e-5)
            shape = (int(p.channels),)
            for name in ("gamma", "beta", "mean", "variance"):
                self.register_buffer(name, _weights(getattr(p, name), shape))
        elif kind == "activation":
            if p.HasField("leakyReLU"):
                self.activation = "leaky_relu"
                self.alpha = float(p.leakyReLU.alpha)
            elif p.HasField("sigmoid"):
                self.activation = "sigmoid"
            else:
                raise ValueError(f"Unsupported activation in {layer.name}.")
        elif kind == "padding":
            if not p.HasField("constant"):
                raise ValueError("Expected constant spatial padding.")
            self.padding = _borders(p.paddingAmounts)
            self.value = float(p.constant.value)
        elif kind in {"add", "multiply"}:
            self.alpha = float(p.alpha)
        elif kind == "upsample":
            if p.mode != 0 or p.fractionalScalingFactor:
                raise ValueError("Only integer nearest-neighbor upsampling is supported.")
            self.factor = tuple(p.scalingFactor or (1, 1))
        elif kind == "concat":
            self.concat_dim = 0 if p.sequenceConcat else 1
        elif kind == "reshape":
            self.target = tuple(p.targetShape)
            if int(p.mode) != 0 or len(self.target) != 4 or self.target[0] != 1:
                raise ValueError("Expected legacy sequence-one CHANNEL_FIRST four-axis reshape.")
        elif kind == "permute":
            self.axes = tuple(p.axis)
            if len(self.axes) != 4 or self.axes[0] != 0:
                raise ValueError("Expected a legacy [S,C,H,W] permutation keeping S=1.")
        elif kind == "slice":
            self.axis = int(p.axis) + 1
            self.start = int(p.startIndex)
            self.end = int(p.endIndex)
            self.step = int(p.stride)
            if self.axis not in {1, 2, 3} or self.step <= 0:
                raise ValueError("Unsupported legacy slice specification.")
        elif kind == "loadConstant":
            shape = tuple(p.shape)
            if len(shape) != 3:
                raise ValueError("Expected a CHW constant.")
            self.register_buffer("constant", _weights(p.data, (1, *shape)))
        elif kind == "unary":
            if int(p.type) != 4:
                raise ValueError("Only the EXP unary operator occurs in the supported model.")
            self.scale = float(p.scale or 1.0)
            self.shift = float(p.shift)
        elif kind == "scale":
            shape = tuple(p.shapeScale)
            if len(shape) == 1:
                broadcast_shape = (1, shape[0], 1, 1)
            elif len(shape) == 3:
                broadcast_shape = (1, *shape)
            else:
                raise ValueError("Expected one-axis or CHW scale weights.")
            self.register_buffer("scale_weight", _weights(p.scale, broadcast_shape))
            self.register_buffer("scale_bias", _weights(p.bias, (1, *tuple(p.shapeBias))) if p.hasBias else None)
        else:
            raise ValueError(f"Unsupported Core ML operation {kind!r} in {layer.name}.")

    def forward(self, *inputs):
        kind = self.kind
        if kind == "loadConstant":
            return self.constant
        x = inputs[0]
        if kind == "convolution":
            if self.same:
                totals = [max(0, (math.ceil(x.shape[-2 + i] / self.stride[i]) - 1) * self.stride[i]
                              + self.dilation[i] * (self.kernel[i] - 1) + 1 - x.shape[-2 + i]) for i in range(2)]
                h, w = totals
                padding = (w // 2, w - w // 2, h // 2, h - h // 2)
            else:
                padding = self.padding
            if any(padding):
                x = F.pad(x, padding)
            return F.conv2d(x, self.weight, self.bias, self.stride, 0, self.dilation, self.groups)
        if kind == "batchnorm":
            return F.batch_norm(x, self.mean, self.variance, self.gamma, self.beta,
                                training=False, momentum=0.0, eps=self.epsilon)
        if kind == "activation":
            return F.leaky_relu(x, negative_slope=self.alpha) if self.activation == "leaky_relu" else torch.sigmoid(x)
        if kind == "padding":
            return F.pad(x, self.padding, value=self.value)
        if kind == "add":
            if len(inputs) == 1:
                return x + self.alpha
            for item in inputs[1:]:
                x = x + item
            return x
        if kind == "multiply":
            if len(inputs) == 1:
                return x * self.alpha
            for item in inputs[1:]:
                x = x * item
            return x
        if kind == "upsample":
            return F.interpolate(x, scale_factor=self.factor, mode="nearest")
        if kind == "concat":
            return torch.cat(inputs, dim=self.concat_dim)
        if kind == "reshape":
            return x.reshape(self.target)
        if kind == "permute":
            return x.permute(self.axes)
        if kind == "slice":
            selectors = [slice(None)] * 4
            selectors[self.axis] = slice(self.start, self.end, self.step)
            return x[tuple(selectors)]
        if kind == "unary":
            return torch.exp(x * self.scale + self.shift)
        if kind == "scale":
            result = x * self.scale_weight
            return result + self.scale_bias if self.scale_bias is not None else result
        raise RuntimeError(f"Unhandled operation: {kind}")


class CoreMLYOLOv3(nn.Module):
    """Batch-one execution of the unmodified published neural-network graph.

    Legacy Core ML tensors are [S,B,C,H,W]. This particular graph keeps S=B=1;
    we elide its B axis and execute [S,C,H,W]. General batches are unsupported.
    The optional ``capture`` argument returns named graph tensors under
    ``result['intermediates']``; it does not alter the normal output values.
    """

    def __init__(self, model_path: str | Path):
        super().__init__()
        path = Path(model_path)
        self.model_sha256 = file_sha256(path)
        if path.stat().st_size != MODEL_BYTES or self.model_sha256 != MODEL_SHA256:
            raise ValueError("The model file differs from Apple's published FP32 YOLOv3.mlmodel.")
        import coremltools as ct
        spec = ct.utils.load_spec(str(path))
        if spec.WhichOneof("Type") != "pipeline" or len(spec.pipeline.models) != 2:
            raise ValueError("Expected Apple's two-stage neural-network/NMS pipeline.")
        network_spec, nms_spec = spec.pipeline.models
        if network_spec.WhichOneof("Type") != "neuralNetwork" or nms_spec.WhichOneof("Type") != "nonMaximumSuppression":
            raise ValueError("Unexpected pipeline component types.")
        image_type = network_spec.description.input[0].type.imageType
        if (image_type.width, image_type.height, image_type.colorSpace) != (416, 416, 20):
            raise ValueError("Expected 416x416 RGB model input.")
        preprocessing = network_spec.neuralNetwork.preprocessing
        if len(preprocessing) != 1 or preprocessing[0].featureName != "image":
            raise ValueError("Unexpected Core ML input preprocessing.")
        scaler = preprocessing[0].scaler
        if any((scaler.redBias, scaler.greenBias, scaler.blueBias, scaler.grayBias)):
            raise ValueError("Unexpected nonzero preprocessing channel bias.")
        self.input_scale = float(scaler.channelScale)
        self.class_names = list(nms_spec.nonMaximumSuppression.stringClassLabels.vector)
        if len(self.class_names) != 80:
            raise ValueError("Expected 80 source-model class labels.")
        nms = nms_spec.nonMaximumSuppression
        self.original_nms = {"iou_threshold": float(nms.iouThreshold),
                             "confidence_threshold": float(nms.confidenceThreshold),
                             "per_class": bool(nms.pickTop.perClass)}
        self.operations = nn.ModuleList()
        self.plan = []
        self.layer_names = []
        self.layer_type_counts = Counter()
        for layer in network_spec.neuralNetwork.layers:
            if len(layer.output) != 1:
                raise ValueError("Expected one output blob per graph node.")
            self.operations.append(_GraphOperation(layer))
            self.plan.append((tuple(layer.input), layer.output[0]))
            self.layer_names.append(layer.name)
            self.layer_type_counts[layer.WhichOneof("layer")] += 1
        self.output_names = tuple(item.name for item in network_spec.description.output)
        if self.output_names != ("raw_confidence", "raw_coordinates"):
            raise ValueError("Unexpected raw output names.")
        self.last_use = {}
        for index, (names, _) in enumerate(self.plan):
            for name in names:
                self.last_use[name] = index
        self.node_to_index = {name: i for i, name in enumerate(self.layer_names)}
        self.loaded_weight_count = sum(buffer.numel() for buffer in self.buffers())
        self.requires_grad_(False)
        self.eval()

    def forward(self, image, capture=()):
        if tuple(image.shape) != (1, 3, 416, 416) or image.dtype != torch.float32:
            raise ValueError("Expected a scaled FP32 tensor of shape [1,3,416,416].")
        first = next(self.buffers())
        if image.device != first.device:
            raise ValueError("Input and all model weights must be on the same device.")
        requested = set(capture)
        if requested - set(self.last_use) - set(self.output_names):
            raise ValueError(f"Unknown capture blobs: {requested - set(self.last_use) - set(self.output_names)}")
        blobs = {"image": image}
        captured = {}
        for index, (operation, (names, output_name)) in enumerate(zip(self.operations, self.plan)):
            output = operation(*(blobs[name] for name in names))
            blobs[output_name] = output
            if output_name in requested:
                captured[output_name] = output
            for name in set(names):
                if self.last_use[name] == index and name not in self.output_names:
                    del blobs[name]
        confidence = blobs["raw_confidence"].reshape(10647, 80)
        coordinates = blobs["raw_coordinates"].reshape(10647, 4)
        result = {"raw_confidence": confidence, "raw_coordinates": coordinates}
        if requested:
            result["intermediates"] = captured
        return result

    def decode_heads_reference(self, heads):
        """Independent standard YOLO mathematics, with anchors read from the spec.

        ``heads`` maps layer0Boxes/layer1Boxes/layer2Boxes to captured raw tensors.
        This is for comparing the graph's reshape/permute/slice decode sequence.
        """
        confidences, coordinates = [], []
        for index, name in enumerate(HEAD_NAMES):
            head = heads[name]
            _, channels, height, width = head.shape
            if channels != 255 or height != width:
                raise ValueError("Unexpected raw YOLO detection head shape.")
            values = head.reshape(3, 85, height, width).permute(0, 2, 3, 1)
            anchor_node = self.operations[self.node_to_index[f"l{index}_c_anchors"]]
            anchors = anchor_node.constant[0, :, 0, 0].reshape(2, 3).transpose(0, 1)
            rows, columns = torch.meshgrid(torch.arange(height, device=head.device, dtype=head.dtype),
                                           torch.arange(width, device=head.device, dtype=head.dtype), indexing="ij")
            grid = torch.stack((columns, rows), dim=-1).unsqueeze(0)
            xy = (torch.sigmoid(values[..., :2]) + grid) / height
            wh = torch.exp(values[..., 2:4]) * anchors[:, None, None, :] / 416.0
            coordinates.append(torch.cat((xy, wh), dim=-1).reshape(-1, 4))
            confidences.append((torch.sigmoid(values[..., 4:5]) * torch.sigmoid(values[..., 5:])).reshape(-1, 80))
        return {"raw_confidence": torch.cat(confidences, dim=0),
                "raw_coordinates": torch.cat(coordinates, dim=0)}
