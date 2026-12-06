"""Select the accelerator explicitly and align FP32 backend settings."""

import torch


def initialize(backend):
    if backend == "npu":
        import torch_npu  # Registers the NPU backend with PyTorch.

        api = torch.npu
        torch.npu.config.allow_internal_format = False
        torch.npu.conv.allow_hf32 = False
        torch.npu.matmul.allow_hf32 = False
    else:
        api = torch.cuda
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if not api.is_available():
        raise RuntimeError(
            f"{backend} is unavailable; this entry does not fall back to CPU"
        )
    device = torch.device(f"{backend}:0")
    api.set_device(device)
    return device, api
