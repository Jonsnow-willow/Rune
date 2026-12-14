"""Row-wise RMS normalization for the scalar backbone, including force training."""

import torch
import triton
import triton.language as tl

from .fusion import RMS_WIDTHS


@triton.jit
def _rms_kernel(
    X, W, DY, VX, VW, OUT, DW, DDY,
    D: tl.constexpr, EPS: tl.constexpr, ORDER: tl.constexpr,
):
    col = tl.arange(0, D)
    row = tl.program_id(0) * D + col
    x = tl.load(X + row)
    w = tl.load(W + col)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / D + tl.full((), EPS, x.dtype))
    z = x * r
    if ORDER == 0:
        out = z * w
    else:
        dy = tl.load(DY + row)
        s = dy * w
        a = tl.sum(z * s, axis=0) / D
        if ORDER == 1:
            out = r * (s - z * a)
            dw = dy * z
        else:
            # Differentiate dx = r (s - z mean(z s)) along (vx,vw).
            # dr = -r^2 mean(z vx), dz = r (vx - z mean(z vx)).
            vx = tl.load(VX + row)
            vw = tl.load(VW + col)
            b = tl.sum(z * vx, axis=0) / D
            dz = r * (vx - z * b)
            ds = dy * vw
            da = tl.sum(dz * s + z * ds, axis=0) / D
            out = r * (ds - dz * a - z * da - r * b * (s - z * a))
            dw = dy * dz
            tl.store(DDY + row, w * dz + z * vw)
        # Reduce over rows separately, avoiding atomics on shared weights.
        tl.store(DW + row, dw)
    tl.store(OUT + row, out)


def _launch(order, x, w, eps, dy=None, vx=None, vw=None):
    rows, width = x.shape
    out = torch.empty_like(x)
    dw = torch.empty_like(x) if order else None
    ddy = torch.empty_like(x) if order == 2 else None
    if rows:
        with torch.cuda.device(x.device):
            _rms_kernel[(rows,)](
                x, w, dy, vx, vw, out, dw, ddy,
                width, eps, order, num_warps=1,
            )
    return out, dw.sum(0) if order else None, ddy


class _RMSGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, dy, eps):
        ctx.save_for_backward(x, w, dy)
        ctx.eps = eps
        return _launch(1, x, w, eps, dy)[:2]

    @staticmethod
    def backward(ctx, vx, vw):
        x, w, dy = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Keep the second derivative differentiable for higher orders.
            r = torch.rsqrt(x.square().mean(-1, keepdim=True) + ctx.eps)
            z, s = x * r, dy * w
            a = (z * s).mean(-1, keepdim=True)
            b = (z * vx).mean(-1, keepdim=True)
            dz, ds = r * (vx - z * b), dy * vw
            da = (dz * s + z * ds).mean(-1, keepdim=True)
            dx = r * (ds - dz * a - z * da - r * b * (s - z * a))
            return dx, (dy * dz).sum(0), w * dz + z * vw, None
        grads = _launch(2, x, w, ctx.eps, dy, vx.contiguous(), vw.contiguous())
        return *grads, None


class _RMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        ctx.save_for_backward(x, w)
        ctx.eps = eps
        return _launch(0, x, w, eps)[0]

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        dx, dw = _RMSGrad.apply(x, w, dy.contiguous(), ctx.eps)
        return dx, dw, None


def rms_norm(x, weight, eps):
    """Normalize the last axis, retaining native behavior outside supported shapes."""
    if (
        not x.is_cuda or x.device != weight.device
        or x.dtype not in (torch.float32, torch.float64) or x.dtype != weight.dtype
        or x.ndim == 0 or x.shape[-1] not in RMS_WIDTHS
        or weight.shape != (x.shape[-1],)
    ):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight
    rows = x.contiguous().view(-1, x.shape[-1])
    return _RMS.apply(rows, weight.contiguous(), eps).view_as(x)
