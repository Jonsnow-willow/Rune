"""Grouped edge aggregation and its differentiable adjoints for Möbius."""

import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_kernel(
    X,
    Y,
    CENTER,
    NEIGHBOR,
    OUT,
    rows,
    GROUPS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    DOT: tl.constexpr,
):
    # Each row covers one (edge, group). Edges and atoms vary between buckets.
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    edge = row // GROUPS
    valid = row < rows
    dst = tl.load(CENTER + edge, mask=valid, other=0)
    src = tl.load(NEIGHBOR + edge, mask=valid, other=0)
    col = tl.arange(0, BLOCK_WIDTH)
    channel = (row % GROUPS)[:, None] * WIDTH + col[None, :]
    mask = valid[:, None] & (col[None, :] < WIDTH)
    x = tl.load(X + src[:, None] * (GROUPS * WIDTH) + channel, mask=mask, other=0.0)
    dest = dst[:, None] * (GROUPS * WIDTH) + channel
    if DOT:
        y = tl.load(Y + dest, mask=mask, other=0.0)
        tl.store(OUT + row, tl.sum(x * y, axis=1), mask=valid)
    else:
        gate = tl.load(Y + row, mask=valid, other=0.0)
        tl.atomic_add(OUT + dest, x * gate[:, None], mask=mask)


class _Grouped(torch.autograd.Function):
    """Two bilinear operations suffice for both first and higher derivatives.

    For one group, aggregation sends gate[e] * x[j] to i. Its gate gradient
    is the dot product x[j] · dy[i]. Differentiating that product sends a
    gated vector back to each endpoint via the same aggregation kernel.
    """

    @staticmethod
    def forward(ctx, x, y, center, neighbor, groups, dot):
        ctx.save_for_backward(x, y, center, neighbor)
        ctx.groups, ctx.dot = groups, dot
        edges = center.numel()
        out = x.new_empty((edges, groups)) if dot else x.new_zeros(x.shape)
        if edges:
            width = x.shape[1] // groups
            block_width = triton.next_power_of_2(width)
            block_rows = max(1, 256 // block_width)
            rows = edges * groups
            grid = (triton.cdiv(rows, block_rows),)
            with torch.cuda.device(x.device):
                _grouped_kernel[grid](
                    x.contiguous(),
                    y.contiguous(),
                    center,
                    neighbor,
                    out,
                    rows,
                    groups,
                    width,
                    block_rows,
                    block_width,
                    dot,
                    num_warps=4,
                )
        return out

    @staticmethod
    def backward(ctx, grad):
        x, y, center, neighbor = ctx.saved_tensors
        grad = grad.contiguous()
        dx = dy = None
        if ctx.needs_input_grad[0]:
            # The adjoint for the source always traverses reversed edges.
            values, gates = (y, grad) if ctx.dot else (grad, y)
            dx = _Grouped.apply(values, gates, neighbor, center, ctx.groups, False)
        if ctx.needs_input_grad[1]:
            dy = _Grouped.apply(x, grad, center, neighbor, ctx.groups, not ctx.dot)
        return dx, dy, None, None, None, None


def scalar_message(values, gates, center, neighbor):
    """Aggregate [N,H] values gated by [E,G] weights, without an [E,H] buffer."""
    if values.ndim != 2 or gates.ndim != 2 or gates.shape[1] == 0:
        raise ValueError("Expected values [N,H] and gates [E,G] with G > 0.")
    if not values.shape[1] or values.shape[1] % gates.shape[1]:
        raise ValueError("The hidden width must be a positive multiple of G.")
    if center.shape != (gates.shape[0],) or neighbor.shape != center.shape:
        raise ValueError("Expected one center and neighbor index per edge.")
    if (
        values.dtype not in (torch.float32, torch.float64)
        or gates.dtype != values.dtype
    ):
        raise TypeError("Values and gates must share a float32 or float64 dtype.")
    if any(t.dtype not in (torch.int32, torch.int64) for t in (center, neighbor)):
        raise TypeError("Edge indices must be int32 or int64.")
    if not values.is_cuda or any(
        t.device != values.device for t in (gates, center, neighbor)
    ):
        raise ValueError("All inputs must be on the same CUDA device.")
    return _Grouped.apply(
        values, gates, center.contiguous(), neighbor.contiguous(), gates.shape[1], False
    )
