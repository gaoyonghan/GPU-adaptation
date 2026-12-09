"""MUSA inference equivalents for the original CUDA kernels."""
import math
import torch
from torch.nn import functional as F


def ska_forward(self, x, weights):
    """Apply the per-position spatial kernel with the original modulo channel grouping."""
    batch, channels, h, w = x.shape
    grouped = weights.shape[1]
    size = math.isqrt(weights.shape[2])
    if size * size != weights.shape[2] or size % 2 != 1 or channels % grouped:
        raise ValueError("Unexpected LSNet spatial kernel layout")
    pad = size // 2
    padded = F.pad(x, (pad, pad, pad, pad))
    accumulator = torch.zeros((batch, channels // grouped, grouped, h, w),
                              device=x.device, dtype=torch.float32 if x.dtype == torch.float16 else x.dtype)
    for row in range(size):
        for col in range(size):
            patch = padded[:, :, row:row+h, col:col+w].reshape(batch, channels // grouped, grouped, h, w)
            weight = weights[:, :, row * size + col].unsqueeze(1)
            accumulator.add_(patch * weight)
    return accumulator.reshape_as(x).to(x.dtype)


def selective_scan_fn(u, delta, A, B, C, D, *, z=None, delta_bias=None,
                      delta_softplus=False, return_last_state=False):
    """Inference form of the published diagonal-state recurrence used by MambaVision."""
    if z is not None or return_last_state or B.ndim != 3 or C.shape != B.shape:
        raise ValueError("Unsupported MambaVision selective-scan layout")
    batch, channels, length = u.shape
    chunk_size = max(1, min(batch, 2_000_000 // (channels * A.shape[1] * length)))
    outputs = []
    for offset in range(0, batch, chunk_size):
        end = offset + chunk_size
        x = u[offset:end].float()
        dt = delta[offset:end].float()
        if delta_bias is not None:
            dt = dt + delta_bias.float()[None, :, None]
        if delta_softplus:
            dt = F.softplus(dt)
        step = dt.unsqueeze(2)
        decay = (step * A.float()[None, :, :, None]).exp()
        state = step * x.unsqueeze(2) * B[offset:end].float().unsqueeze(1)
        stride = 1
        while stride < length:
            state = torch.cat((state[..., :stride], state[..., stride:] + decay[..., stride:] * state[..., :-stride]), dim=-1)
            decay = torch.cat((decay[..., :stride], decay[..., stride:] * decay[..., :-stride]), dim=-1)
            stride *= 2
        y = (state * C[offset:end].float().unsqueeze(1)).sum(dim=2)
        if D is not None:
            y = y + x * D.float()[None, :, None]
        outputs.append(y.to(u.dtype))
    return torch.cat(outputs, dim=0)
