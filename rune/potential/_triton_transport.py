"""Fused per-order angular transport and its mixed second derivatives."""

import torch
import triton
import triton.language as tl

from ._triton_probes import _check_angular


@triton.jit
def _edges(
    X,
    B,
    T,
    Injection,
    Center,
    Neighbor,
    Y,
    DX,
    DB,
    DT,
    DI,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    # One edge per program. Keep channel x component values in registers.
    edge = tl.program_id(0)
    dst = tl.load(Center + edge)
    src = tl.load(Neighbor + edge)
    c = tl.arange(0, 32)
    k = tl.arange(0, BLOCK)
    offset = c[:, None] * K + k[None, :]
    active = k < K
    x = tl.load(X + src * (32 * K) + offset, active[None, :], other=0.0)
    b = tl.load(B + edge * K + k, active, other=0.0)
    t = tl.load(T + edge * 32 + c)
    i = tl.load(Injection + edge * 32 + c)
    if BACKWARD:
        dy = tl.load(Y + dst * (32 * K) + offset, active[None, :], other=0.0)
        tl.atomic_add(DX + src * (32 * K) + offset, dy * t[:, None], active[None, :])
        tl.store(DB + edge * K + k, tl.sum(dy * i[:, None], axis=0), active)
        tl.store(DT + edge * 32 + c, tl.sum(dy * x, axis=1))
        tl.store(DI + edge * 32 + c, tl.sum(dy * b[None, :], axis=1))
    else:
        contribution = x * t[:, None] + b[None, :] * i[:, None]
        tl.atomic_add(Y + dst * (32 * K) + offset, contribution, active[None, :])


class _Transport(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, b, t, i, center, neighbor):
        ctx.save_for_backward(x, b, t, i, center, neighbor)
        out = torch.zeros_like(x)
        k = x.shape[-1]
        with torch.cuda.device(x.device):
            _edges[(center.numel(),)](
                x,
                b,
                t,
                i,
                center,
                neighbor,
                out,
                None,
                None,
                None,
                None,
                k,
                triton.next_power_of_2(k),
                False,
                num_warps=4,
            )
        return out

    @staticmethod
    def backward(ctx, dy):
        grads = _Adjoint.apply(dy.contiguous(), *ctx.saved_tensors)
        return *grads, None, None


class _Adjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dy, x, b, t, i, center, neighbor):
        ctx.save_for_backward(dy, x, b, t, i, center, neighbor)
        dx = torch.zeros_like(x)
        db, dt, di = torch.empty_like(b), torch.empty_like(t), torch.empty_like(i)
        k = x.shape[-1]
        with torch.cuda.device(x.device):
            _edges[(center.numel(),)](
                x,
                b,
                t,
                i,
                center,
                neighbor,
                dy,
                dx,
                db,
                dt,
                di,
                k,
                triton.next_power_of_2(k),
                True,
                num_warps=4,
            )
        return dx, db, dt, di

    @staticmethod
    def backward(ctx, ux, ub, ut, ui):
        # F((x,b), (t,i)) is bilinear. For the incoming tangent (u,v),
        # dF = F(u, gates) + F(features, v). The four mixed partials
        # are the same adjoint evaluated at u and v, with dy unchanged.
        dy, x, b, t, i, center, neighbor = ctx.saved_tensors
        ux, ub, ut, ui = (a.contiguous() for a in (ux, ub, ut, ui))
        ddy = _Transport.apply(ux, ub, t, i, center, neighbor)
        ddy = ddy + _Transport.apply(x, b, ut, ui, center, neighbor)
        mixed = _Adjoint.apply(dy, ux, ub, ut, ui, center, neighbor)
        return ddy, *mixed, None, None


def transport(mixed, basis, transport_gate, injection_gate, center, neighbor):
    """Accumulate gated neighbor states and edge harmonics into the centers."""
    _check_angular(mixed, basis, center, neighbor)
    for gate in (transport_gate, injection_gate):
        if gate.shape != (center.numel(), 32) or gate.device != mixed.device or gate.dtype != mixed.dtype:
            raise ValueError("Expected [E,32] gates matching the state device and dtype.")
    return _Transport.apply(
        mixed.contiguous(),
        basis.contiguous(),
        transport_gate.contiguous(),
        injection_gate.contiguous(),
        center.contiguous(),
        neighbor.contiguous(),
    )
