"""NPU-only device selection and synchronized timing helpers."""
import re
import torch
import torch_npu

def select_device(request="npu:0"):
    match = re.fullmatch(r"npu:([0-9]+)", request)
    if not match:
        raise ValueError("Supported devices: npu:N")
    if not torch.npu.is_available():
        raise RuntimeError("torch_npu reports that no Ascend NPU is available")
    index = int(match.group(1))
    if index >= torch.npu.device_count():
        raise RuntimeError(f"NPU device index unavailable: {index}")
    torch.npu.set_device(index)
    return torch.device("npu", index)

def synchronize(device):
    if device.type != "npu":
        raise ValueError("Only NPU execution is supported")
    torch.npu.synchronize(device)

def device_name(device):
    return torch.npu.get_device_name(device)

def execution_info(device):
    return {"backend": "npu", "torch_npu": torch_npu.__version__,
            "npu_name": device_name(device), "visible_npu_count": torch.npu.device_count()}
