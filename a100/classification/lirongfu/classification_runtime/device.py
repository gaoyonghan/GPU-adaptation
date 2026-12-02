"""Validate the requested device; never change it silently."""


def require_device(torch, requested):
    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device {requested!r} requested but CUDA is unavailable"
            )
        index = torch.cuda.current_device() if device.index is None else device.index
        if index < 0 or index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device index {index} is unavailable")
        return torch.device(f"cuda:{index}")
    if device.type != "cpu":
        raise ValueError(f"Unsupported classification backend device: {requested}")
    return device
