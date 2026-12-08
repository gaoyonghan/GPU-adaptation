"""Configure, report and lock the Ascend NPU execution backend."""
from contextlib import contextmanager
import fcntl
import os
import torch
import torch_npu


def configure_backend():
    torch.manual_seed(0)


def check_npu(device):
    parsed = torch.device(device)
    if parsed.type != "npu" or parsed.index is None:
        raise RuntimeError("Expected one explicit NPU device such as npu:0")
    if not torch.npu.is_available():
        raise RuntimeError("Ascend NPU is unavailable")
    torch.npu.set_device(parsed.index)
    return dict(backend="npu", device=str(parsed),
                device_name=torch.npu.get_device_name(parsed.index),
                torch=torch.__version__, torch_npu=torch_npu.__version__)


def execution_info():
    return dict(backend="npu", torch=torch.__version__, torch_npu=torch_npu.__version__)


@contextmanager
def directory_lock(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)
