"""Lazy CUDA/MLU selection. The CUDA branch never imports torch_mlu."""
import importlib
import importlib.util
import torch

def select_device(request="auto"):
    if request=="auto":
        if torch.cuda.is_available():
            request="cuda:0"
        elif importlib.util.find_spec("torch_mlu") is not None:
            request="mlu:0"
        else:
            raise RuntimeError("No CUDA or MLU runtime available; install the selected hardware environment")
    kind, _, index=request.partition(":")
    index=int(index or 0)
    if kind=="cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable: use the CUDA PyTorch environment and check the NVIDIA driver")
        if index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device index unavailable: {index}")
        device=torch.device("cuda",index)
        torch.cuda.set_device(device)
        return device
    if kind=="mlu":
        importlib.import_module("torch_mlu")
        if not torch.mlu.is_available():
            raise RuntimeError("MLU unavailable: use the Cambricon environment and expose MLU device nodes")
        device=torch.device("mlu",index)
        torch.mlu.set_device(device)
        return device
    raise ValueError("Supported devices: auto, cuda:N, mlu:N")

def synchronize(device):
    if device.type=="cuda":torch.cuda.synchronize(device)
    elif device.type=="mlu":torch.mlu.synchronize(device)
    else:raise ValueError("Unsupported device")

def device_name(device):
    return torch.cuda.get_device_name(device) if device.type=="cuda" else torch.mlu.get_device_name(device)

def execution_info(device):
    if device.type=="cuda":
        return {"backend":"cuda","cuda":torch.version.cuda,
                "cudnn":torch.backends.cudnn.version(),
                "matmul_tf32":torch.backends.cuda.matmul.allow_tf32,
                "cudnn_tf32":torch.backends.cudnn.allow_tf32}
    extension=importlib.import_module("torch_mlu")
    return {"backend":"mlu","torch_mlu":extension.__version__,
            "cnnl_tf32":torch.backends.cnnl.allow_tf32,
            "matmul_tf32":torch.backends.mlu.matmul.allow_tf32}
