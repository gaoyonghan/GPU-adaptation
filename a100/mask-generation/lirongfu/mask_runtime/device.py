"""Device capabilities shared by benchmark and request entry points."""


def validate_device(spec, device, *, full_benchmark=False):
    backend = spec["backend"]
    fixed_cuda = backend in {"video", "sec", "sam31", "falcon"} or (
        backend == "gold" and full_benchmark
    )
    if fixed_cuda and device not in {"cuda", "cuda:0"}:
        raise ValueError(
            f"{backend} requires the first visible CUDA device; use "
            "CUDA_VISIBLE_DEVICES to select the GPU and --device cuda"
        )
    if device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
