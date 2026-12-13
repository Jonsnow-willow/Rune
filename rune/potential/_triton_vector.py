"""Transient Cartesian vector messages and their force-training derivatives."""

import torch
import triton
import triton.language as tl


@triton.jit
def _vector_kernel(
    X, G, U, Center, Neighbor,
    Y, DY, DX, DG, DU, VX, VG, VU,
    edges, BLOCK: tl.constexpr, ORDER: tl.constexpr,
):
    # Y[i,k,c] += X[j,c] * G[e,c] * U[e,k]. Keep the 32 channels
    # contiguous for both the atomic writes and the subsequent vector mix.
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    c = tl.arange(0, 32)
    valid = e < edges
    i = tl.load(Center + e, valid, other=0)
    j = tl.load(Neighbor + e, valid, other=0)
    src = j[:, None] * 32 + c[None, :]
    gate = e[:, None] * 32 + c[None, :]
    dst = i[:, None] * 96 + c[None, :]
    x = tl.load(X + src, valid[:, None], other=0.0)
    g = tl.load(G + gate, valid[:, None], other=0.0)
    weight = x * g
    if ORDER > 0:
        dot = tl.full((BLOCK, 32), 0.0, x.dtype)
    if ORDER == 2:
        vx = tl.load(VX + src, valid[:, None], other=0.0)
        vg = tl.load(VG + gate, valid[:, None], other=0.0)
        dweight = vx * g + x * vg
        vdot = tl.full((BLOCK, 32), 0.0, x.dtype)
    for k in tl.static_range(3):
        u = tl.load(U + e * 3 + k, valid, other=0.0)
        slot = dst + k * 32
        if ORDER == 0:
            tl.atomic_add(Y + slot, weight * u[:, None], valid[:, None], sem="relaxed")
        else:
            dy = tl.load(DY + slot, valid[:, None], other=0.0)
            dot += dy * u[:, None]
            if ORDER == 1:
                du = tl.sum(dy * weight, axis=1)
            else:
                # Differentiate the adjoint in direction (vx, vg, vu).
                # The derivative w.r.t. DY is the full forward tangent.
                vu = tl.load(VU + e * 3 + k, valid, other=0.0)
                vdot += dy * vu[:, None]
                tangent = dweight * u[:, None] + weight * vu[:, None]
                tl.atomic_add(Y + slot, tangent, valid[:, None], sem="relaxed")
                du = tl.sum(dy * dweight, axis=1)
            tl.store(DU + e * 3 + k, du, valid)
    if ORDER > 0:
        if ORDER == 1:
            dx = g * dot
            dg = x * dot
        else:
            dx = vg * dot + g * vdot
            dg = vx * dot + x * vdot
        tl.atomic_add(DX + src, dx, valid[:, None], sem="relaxed")
        tl.store(DG + gate, dg, valid[:, None])


def _launch(order, x, g, u, center, neighbor, dy=None, vx=None, vg=None, vu=None):
    y = dx = dg = du = None
    if order != 1:
        y = x.new_zeros((x.shape[0], 3, 32))
    if order:
        dx = torch.zeros_like(x)
        dg, du = torch.empty_like(g), torch.empty_like(u)
    edges = center.numel()
    if edges:
        block = 4
        with torch.cuda.device(x.device):
            _vector_kernel[(triton.cdiv(edges, block),)](
                x, g, u, center, neighbor,
                y, dy, dx, dg, du, vx, vg, vu,
                edges, BLOCK=block, ORDER=order, num_warps=4,
            )
    return y, dx, dg, du


class _Vector(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, u, center, neighbor):
        ctx.save_for_backward(x, g, u, center, neighbor)
        return _launch(0, x, g, u, center, neighbor)[0]

    @staticmethod
    def backward(ctx, dy):
        grads = _Adjoint.apply(dy.contiguous(), *ctx.saved_tensors)
        return *grads, None, None


class _Adjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dy, x, g, u, center, neighbor):
        ctx.save_for_backward(dy, x, g, u, center, neighbor)
        return _launch(1, x, g, u, center, neighbor, dy)[1:]

    @staticmethod
    def backward(ctx, vx, vg, vu):
        dy, x, g, u, center, neighbor = ctx.saved_tensors
        vx, vg, vu = vx.contiguous(), vg.contiguous(), vu.contiguous()
        if torch.is_grad_enabled():
            # Retain a differentiable graph for orders beyond force training.
            # Each argument enters linearly, so vary one argument at a time.
            pairs = (center, neighbor)
            ddy = (
                _Vector.apply(vx, g, u, *pairs)
                + _Vector.apply(x, vg, u, *pairs)
                + _Vector.apply(x, g, vu, *pairs)
            )
            _, dg_x, du_x = _Adjoint.apply(dy, vx, g, u, *pairs)
            dx_g, _, du_g = _Adjoint.apply(dy, x, vg, u, *pairs)
            dx_u, dg_u, _ = _Adjoint.apply(dy, x, g, vu, *pairs)
            return ddy, dx_g + dx_u, dg_x + dg_u, du_x + du_g, None, None
        grads = _launch(2, x, g, u, center, neighbor, dy, vx, vg, vu)
        return *grads, None, None


def vector_message(source, gates, unit, center, neighbor):
    """Return [N,3,32] gated sums without materializing [E,32,3] edge vectors."""
    if source.ndim != 2 or source.shape[1] != 32:
        raise ValueError("Expected scalar channels [N,32].")
    edges = center.numel()
    if center.ndim != 1 or neighbor.shape != center.shape:
        raise ValueError("Expected one center and one neighbor per edge.")
    if gates.shape != (edges, 32) or unit.shape != (edges, 3):
        raise ValueError("Expected gates [E,32] and unit vectors [E,3].")
    if source.dtype not in (torch.float32, torch.float64) or not (
        source.dtype == gates.dtype == unit.dtype
    ):
        raise TypeError("Vector inputs must share a float32 or float64 dtype.")
    if any(t.dtype not in (torch.int32, torch.int64) for t in (center, neighbor)):
        raise TypeError("Edge indices must be int32 or int64.")
    inputs = (source, gates, unit, center, neighbor)
    if not source.is_cuda or any(t.device != source.device for t in inputs):
        raise ValueError("All inputs must be on the same CUDA device.")
    return _Vector.apply(*(t.contiguous() for t in inputs))
