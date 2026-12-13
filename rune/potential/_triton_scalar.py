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
        tl.atomic_add(OUT + dest, x * gate[:, None], mask=mask, sem="relaxed")


@triton.jit
def _grouped_vjp_kernel(
    X, G, DY, Center, Neighbor,
    VX, VG, DX, DG, DDY,
    rows, GROUPS: tl.constexpr, BLOCK: tl.constexpr, SECOND: tl.constexpr,
):
    # Each row is an edge and a group of 32 channels. Share a single load
    # of dy[i] between the source scatter and the gate derivative.
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    edge = row // GROUPS
    valid = row < rows
    i = tl.load(Center + edge, valid, other=0)
    j = tl.load(Neighbor + edge, valid, other=0)
    channel = (row % GROUPS)[:, None] * 32 + tl.arange(0, 32)[None, :]
    src = j[:, None] * (GROUPS * 32) + channel
    dst = i[:, None] * (GROUPS * 32) + channel
    dy = tl.load(DY + dst, valid[:, None], other=0.0)
    x = tl.load(X + src, valid[:, None], other=0.0)
    g = tl.load(G + row, valid, other=0.0)
    if SECOND:
        vx = tl.load(VX + src, valid[:, None], other=0.0)
        vg = tl.load(VG + row, valid, other=0.0)
        tangent = vx * g[:, None] + x * vg[:, None]
        tl.atomic_add(DDY + dst, tangent, valid[:, None], sem="relaxed")
        x, g = vx, vg
    tl.atomic_add(DX + src, dy * g[:, None], valid[:, None], sem="relaxed")
    tl.store(DG + row, tl.sum(x * dy, axis=1), valid)


def _vjp(x, g, dy, center, neighbor, vx=None, vg=None):
    second = vx is not None
    dx, dg = torch.zeros_like(x), torch.empty_like(g)
    ddy = torch.zeros_like(dy) if second else None
    if g.numel():
        block = 8
        with torch.cuda.device(x.device):
            _grouped_vjp_kernel[(triton.cdiv(g.numel(), block),)](
                x, g, dy, center, neighbor,
                vx, vg, dx, dg, ddy,
                g.numel(), GROUPS=g.shape[1], BLOCK=block, SECOND=second,
                num_warps=4,
            )
    return dx, dg, ddy


class _GroupedAdjoint(torch.autograd.Function):
    """Fuse both partials and their mixed derivatives for 32-channel groups."""

    @staticmethod
    def forward(ctx, x, g, dy, center, neighbor):
        ctx.save_for_backward(x, g, dy, center, neighbor)
        return _vjp(x, g, dy, center, neighbor)[:2]

    @staticmethod
    def backward(ctx, vx, vg):
        x, g, dy, center, neighbor = ctx.saved_tensors
        vx, vg = vx.contiguous(), vg.contiguous()
        if torch.is_grad_enabled():
            # Keep higher orders differentiable. For bilinear F the two
            # mixed terms are its adjoint at (vx,vg), and the derivative
            # w.r.t. the incoming dy is F(vx,g) + F(x,vg).
            dx, dg = _GroupedAdjoint.apply(vx, vg, dy, center, neighbor)
            args = center, neighbor, g.shape[1], False
            ddy = _Grouped.apply(vx, g, *args) + _Grouped.apply(x, vg, *args)
        else:
            dx, dg, ddy = _vjp(x, g, dy, center, neighbor, vx, vg)
        return dx, dg, ddy, None, None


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
        if (
            not ctx.dot
            and x.shape[1] == 32 * ctx.groups
            and all(ctx.needs_input_grad[:2])
        ):
            dx, dy = _GroupedAdjoint.apply(
                x.contiguous(), y.contiguous(), grad, center, neighbor
            )
            return dx, dy, None, None, None, None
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
