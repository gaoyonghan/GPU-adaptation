"""Inference-only real, variable-B/C selective scan used by this pinned model.
Affine prefix composition implements x[t]=exp(delta[t]*A)*x[t-1]+delta[t]*B[t]*u[t].
No CUDA extension, approximation, state truncation, or weight modification.
Floating point addition is reassociated relative to the sequential reference.
"""
import torch
import torch.nn.functional as F

def selective_scan_fn(u, delta, A, B, C, D=None, z=None, delta_bias=None,
                      delta_softplus=False, return_last_state=False):
    if A.is_complex() or B.ndim != 3 or C.ndim != 3:
        raise NotImplementedError("Only the pinned MambaVision real variable-B/C scan is supported")
    original_dtype=u.dtype
    u=u.float(); delta=delta.float(); A=A.float(); B=B.float(); C=C.float()
    if delta_bias is not None: delta=delta+delta_bias.float()[None,:,None]
    if delta_softplus: delta=F.softplus(delta)
    # B,D,L,N; prefix pairs (a,b) compose as (a2*a1,b2+a2*b1).
    a=torch.exp(delta.unsqueeze(-1)*A[None,:,None,:])
    states=(delta*u).unsqueeze(-1)*B.transpose(1,2)[:,None,:,:]
    offset=1
    while offset<u.shape[-1]:
        states=torch.cat((states[:,:,:offset,:],
                          states[:,:,offset:,:]+a[:,:,offset:,:]*states[:,:,:-offset,:]),dim=2)
        a=torch.cat((a[:,:,:offset,:],a[:,:,offset:,:]*a[:,:,:-offset,:]),dim=2)
        offset*=2
    last=states[:,:,-1,:]
    out=(states*C.transpose(1,2)[:,None,:,:]).sum(dim=-1)
    if D is not None: out=out+u*D.float()[None,:,None]
    if z is not None: out=out*F.silu(z.float())
    out=out.to(original_dtype)
    return (out,last) if return_last_state else out
