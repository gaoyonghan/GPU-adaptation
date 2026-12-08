"""Restore the exact HF classifier structure, then strictly load every tensor."""
from pathlib import Path
import torch
from aim.v1.torch.models import AIMForImageClassification


def load_checkpoint_model(native_config, checkpoint_path):
    checkpoint = torch.load(str(Path(checkpoint_path)), map_location="cpu", weights_only=True, mmap=True)
    with torch.device("meta"):
        model = AIMForImageClassification(native_config)
        bias = checkpoint.get("head.linear.bias")
        restored_bias = bias is not None and model.head.linear.bias is None
        if restored_bias:
            if tuple(bias.shape) != (model.head.linear.out_features,):
                raise RuntimeError("Checkpoint classifier bias has an incompatible shape")
            # Restore the published head, rather than dropping the learned bias.
            model.head.linear = torch.nn.Linear(model.head.linear.in_features,
                                                model.head.linear.out_features, bias=True)
    result = model.load_state_dict(checkpoint, strict=True, assign=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError("Checkpoint loading was incomplete")
    if bias is not None and not torch.equal(model.head.linear.bias.detach(), bias):
        raise RuntimeError("Learned classifier bias was not restored exactly")
    information = dict(strict=True, assign=True, restored_classifier_bias=bool(restored_bias),
                       checkpoint_tensor_count=len(checkpoint),
                       classifier_bias_shape=list(bias.shape) if bias is not None else None,
                       classifier_bias_loaded_exactly=bias is not None)
    return model.float(), information
