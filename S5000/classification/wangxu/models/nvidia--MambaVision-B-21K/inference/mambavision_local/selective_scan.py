"""PyTorch inference recurrence for the input layout used by MambaVision."""
import torch
import torch.nn.functional as F


def selective_scan_fn(u, delta, A, B, C, D, *, z=None, delta_bias, delta_softplus, return_last_state=None):
    if (z is not None or return_last_state or not delta_softplus
            or u.ndim != 3 or A.ndim != 2 or B.ndim != 3 or C.shape != B.shape):
        raise ValueError("Unsupported selective scan arguments for MambaVision inference")
    batch, channels, length = u.shape
    state_size = A.shape[1]
    if (delta.shape != u.shape or A.shape[0] != channels
            or B.shape != (batch, state_size, length)
            or D.shape != (channels,) or delta_bias.shape != (channels,)):
        raise ValueError("Unexpected MambaVision selective scan tensor shapes")
    if any(x.device != u.device or x.dtype != torch.float32 for x in (u, delta, A, B, C, D, delta_bias)):
        raise ValueError("MambaVision selective scan requires FP32 tensors on one device")

    step = F.softplus(delta + delta_bias[None, :, None])
    state = u.new_zeros((batch, channels, state_size))
    output = torch.empty_like(u)
    for t in range(length):
        dt = step[:, :, t, None]
        signal = u[:, :, t, None]
        state = torch.exp(dt * A[None, :, :]) * state + dt * signal * B[:, None, :, t]
        output[:, :, t] = (state * C[:, None, :, t]).sum(dim=-1) + u[:, :, t] * D
    return output
