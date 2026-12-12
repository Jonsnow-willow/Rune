"""Modified Chebyshev message basis with a differentiable first derivative."""

import torch
import triton
import triton.language as tl


@triton.jit
def _basis_kernel(X, F, D, DD, n, K: tl.constexpr, BLOCK: tl.constexpr):
    edge = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = edge < n
    x = tl.load(X + edge, mask, other=0.0)
    zero = tl.full((BLOCK,), 0.0, x.dtype)
    one = zero + 1.0
    t, u = one, x
    dt, du = zero, one
    ddt, ddu = zero, zero
    twice_x = 2.0 * x
    for k in tl.static_range(0, K):
        slot = edge * K + k
        tl.store(F + slot, (t + 1.0) * 0.5, mask)
        tl.store(D + slot, dt * 0.5, mask)
        tl.store(DD + slot, ddt * 0.5, mask)
        # Differentiate T[k+2] = 2*x*T[k+1] - T[k] twice with respect to x.
        ddt, ddu = ddu, twice_x * ddu + 4.0 * du - ddt
        dt, du = du, twice_x * du + 2.0 * u - dt
        t, u = u, twice_x * u - t


class _Core(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, k):
        f, d, dd = x.new_empty((3, *x.shape, k)).unbind(0)
        if x.numel():
            with torch.cuda.device(x.device):
                _basis_kernel[(triton.cdiv(x.numel(), 128),)](
                    x.contiguous(),
                    f,
                    d,
                    dd,
                    x.numel(),
                    k,
                    128,
                )
        # Returning d makes it a differentiable output for force-loss training.
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(d, dd)
        return f, d

    @staticmethod
    def backward(ctx, grad_f, grad_d):
        if grad_f is None and grad_d is None:
            return None, None
        d, dd = ctx.saved_tensors
        dx = grad_f * d if grad_f is not None else None
        if grad_d is not None:
            dx = grad_d * dd if dx is None else torch.addcmul(dx, grad_d, dd)
        return (dx.sum(-1) if dx is not None else None), None


def message_basis(r, cutoff, k):
    """Return [..., k] basis values. The first column is the cutoff envelope."""
    fc = torch.where(
        r < cutoff, 0.5 * torch.cos(torch.pi * r / cutoff) + 0.5, torch.zeros_like(r)
    )
    if k == 1:
        return fc.unsqueeze(-1)
    x = 2.0 * (r.clamp_max(cutoff) / cutoff - 1.0) ** 2 - 1.0
    core, _ = _Core.apply(x, k)
    return core * fc.unsqueeze(-1)
