"""Fused per-order angular transport and its mixed second derivatives."""

import torch
import triton
import triton.language as tl

from ._triton_probes import _channel_tile, _check_angular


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
    channels,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_C: tl.constexpr,
    FULL: tl.constexpr,
    TILED: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    # One owner per edge, including the sum across all channel tiles for DB.
    if FULL:
        channels = BLOCK_C
    edge = tl.program_id(0).to(tl.int64)
    dst = tl.load(Center + edge).to(tl.int64)
    src = tl.load(Neighbor + edge).to(tl.int64)
    k = tl.arange(0, BLOCK_K)
    active = k < K
    b = tl.load(B + edge * K + k, active, other=0.0)
    if BACKWARD:
        db = tl.full((BLOCK_K,), 0, b.dtype)
    end = channels if TILED else BLOCK_C
    for start in range(0, end, BLOCK_C):
        c = start + tl.arange(0, BLOCK_C)
        offset = c[:, None] * K + k[None, :]
        source = src * (channels * K) + offset
        destination = dst * (channels * K) + offset
        gate = edge * channels + c
        mask = active[None, :]
        if FULL:
            t = tl.load(T + gate)
            i = tl.load(Injection + gate)
        else:
            mask = mask & (c[:, None] < channels)
            t = tl.load(T + gate, c < channels, other=0.0)
            i = tl.load(Injection + gate, c < channels, other=0.0)
        x = tl.load(X + source, mask, other=0.0)
        if BACKWARD:
            dy = tl.load(Y + destination, mask, other=0.0)
            tl.atomic_add(DX + source, dy * t[:, None], mask)
            db += tl.sum(dy * i[:, None], axis=0)
            tl.store(DT + gate, tl.sum(dy * x, axis=1), c < channels)
            tl.store(DI + gate, tl.sum(dy * b[None, :], axis=1), c < channels)
        else:
            contribution = x * t[:, None] + b[None, :] * i[:, None]
            tl.atomic_add(Y + destination, contribution, mask)
    if BACKWARD:
        tl.store(DB + edge * K + k, db, active)


def _launch(x, b, t, i, center, neighbor, y, dx=None, db=None, dt=None, di=None):
    if not center.numel():
        return
    channels, k = x.shape[-2:]
    block_c, full, tiled = _channel_tile(channels)
    with torch.cuda.device(x.device):
        _edges[(center.numel(),)](
            x, b, t, i, center, neighbor, y, dx, db, dt, di, channels,
            K=k, BLOCK_K=triton.next_power_of_2(k), BLOCK_C=block_c,
            FULL=full, TILED=tiled, BACKWARD=dx is not None, num_warps=4,
        )


class _Transport(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, b, t, i, center, neighbor):
        ctx.save_for_backward(x, b, t, i, center, neighbor)
        out = torch.zeros_like(x)
        _launch(x, b, t, i, center, neighbor, out)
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
        _launch(x, b, t, i, center, neighbor, dy, dx, db, dt, di)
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
        if (gate.shape != (center.numel(), mixed.shape[1])
                or gate.device != mixed.device or gate.dtype != mixed.dtype):
            raise ValueError("Expected [E,C] gates matching the state device and dtype.")
    return _Transport.apply(
        mixed.contiguous(),
        basis.contiguous(),
        transport_gate.contiguous(),
        injection_gate.contiguous(),
        center.contiguous(),
        neighbor.contiguous(),
    )
