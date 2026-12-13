"""SiLU with a fused double backward for force and virial training."""

import torch
import triton
import triton.language as tl


@triton.jit
def _silu_double_backward(X, DY, V, DX, DDY, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    x = tl.load(X + i, mask, other=0.0)
    dy = tl.load(DY + i, mask, other=0.0)
    v = tl.load(V + i, mask, other=0.0)
    # For y = x * sigmoid(x), differentiate dy * y'(x) in both inputs.
    s = 1.0 / (1.0 + tl.exp(-x))
    first = s * (1.0 + x * (1.0 - s))
    second = s * (1.0 - s) * (2.0 + x * (1.0 - 2.0 * s))
    tl.store(DX + i, v * dy * second, mask)
    tl.store(DDY + i, v * first, mask)


class _SiLUGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dy):
        ctx.save_for_backward(x, dy)
        return torch.ops.aten.silu_backward(dy, x)

    @staticmethod
    def backward(ctx, v):
        x, dy = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Leave the result differentiable for higher-order callers.
            s = x.sigmoid()
            first = s * (1 + x * (1 - s))
            second = s * (1 - s) * (2 + x * (1 - 2 * s))
            return v * dy * second, v * first
        dx, ddy = torch.empty_like(x), torch.empty_like(x)
        if x.numel():
            with torch.cuda.device(x.device):
                _silu_double_backward[(triton.cdiv(x.numel(), 512),)](
                    x, dy.contiguous(), v.contiguous(), dx, ddy, x.numel(), 512
                )
        return dx, ddy


class _SiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.nn.functional.silu(x)

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        return _SiLUGrad.apply(x, dy)


def edge_silu(x):
    return _SiLU.apply(x.contiguous())
