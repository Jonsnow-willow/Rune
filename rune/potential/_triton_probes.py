"""CUDA contractions for the two endpoint probes of one angular order.

The caller selects the fast path for contiguous [N, C, K] states. Basis
rows and upstream gradients may be views, including zero-stride expansions.
Neighbor parity is applied by the message block, outside these contractions.
"""

import torch
import triton
import triton.language as tl


def _channel_tile(channels):
    # Bound the live tile to at most 64 x 16 components. A whole row can
    # still span several tiles, with one program owning its basis gradient.
    block_c = min(64, max(8, triton.next_power_of_2(channels)))
    return block_c, channels == block_c, channels > block_c


@triton.jit
def _probe_kernel(
    State, Basis, Center, Neighbor,
    GradC, GradN, GradState, GradBasis,
    PrimalState, PrimalBasis, OutC, OutN,
    edges, channels, stride_i, stride_j,
    stride_be, stride_bk, stride_ce, stride_cc,
    stride_ne, stride_nc, stride_pe, stride_pk,
    K: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_E: tl.constexpr,
    BLOCK_C: tl.constexpr, FULL: tl.constexpr, TILED: tl.constexpr, ORDER: tl.constexpr,
):
    # Fold strides and masks for exact tiles. Tail widths share a kernel.
    if FULL:
        channels = BLOCK_C
    e = (tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)).to(tl.int64)
    k = tl.arange(0, BLOCK_K)
    valid = e < edges
    i = tl.load(Center + e * stride_i, mask=valid, other=0).to(tl.int64)
    j = tl.load(Neighbor + e * stride_j, mask=valid, other=0).to(tl.int64)
    mask = valid[:, None] & (k[None, :] < K)
    y = tl.load(
        Basis + e[:, None] * stride_be + k[None, :] * stride_bk,
        mask=mask, other=0.0,
    )
    if ORDER == 2:
        b = tl.load(
            PrimalBasis + e[:, None] * stride_pe + k[None, :] * stride_pk,
            mask=mask, other=0.0,
        )
    if ORDER != 0:
        dy = tl.full((BLOCK_E, BLOCK_K), 0, y.dtype)

    end = channels if TILED else BLOCK_C
    for start in range(0, end, BLOCK_C):
        c = start + tl.arange(0, BLOCK_C)
        component = c[None, :, None] * K + k[None, None, :]
        ix = i[:, None, None] * (channels * K) + component
        jx = j[:, None, None] * (channels * K) + component
        ec = e[:, None] * channels + c[None, :]
        active = valid[:, None]
        state_mask = mask[:, None, :]
        if not FULL:
            active = active & (c[None, :] < channels)
            state_mask = state_mask & (c[None, :, None] < channels)
        x_i = tl.load(State + ix, mask=state_mask, other=0.0)
        x_j = tl.load(State + jx, mask=state_mask, other=0.0)
        if ORDER == 0:
            tl.store(OutC + ec, tl.sum(x_i * y[:, None, :], axis=2), mask=active)
            tl.store(OutN + ec, tl.sum(x_j * y[:, None, :], axis=2), mask=active)
        else:
            gc = tl.load(
                GradC + e[:, None] * stride_ce + c[None, :] * stride_cc,
                mask=active, other=0.0,
            )
            gn = tl.load(
                GradN + e[:, None] * stride_ne + c[None, :] * stride_nc,
                mask=active, other=0.0,
            )
            # The same bilinear adjoint applies on both backward passes.
            dy += tl.sum(gc[:, :, None] * x_i + gn[:, :, None] * x_j, axis=1)
            tl.atomic_add(GradState + ix, gc[:, :, None] * y[:, None, :], mask=state_mask)
            tl.atomic_add(GradState + jx, gn[:, :, None] * y[:, None, :], mask=state_mask)
            if ORDER == 2:
                # Each upstream gradient receives both cross terms.
                p_i = tl.load(PrimalState + ix, mask=state_mask, other=0.0)
                p_j = tl.load(PrimalState + jx, mask=state_mask, other=0.0)
                dc = tl.sum(x_i * b[:, None, :] + p_i * y[:, None, :], axis=2)
                dn = tl.sum(x_j * b[:, None, :] + p_j * y[:, None, :], axis=2)
                tl.store(OutC + ec, dc, mask=active)
                tl.store(OutN + ec, dn, mask=active)
    if ORDER != 0:
        tl.store(GradBasis + e[:, None] * K + k[None, :], dy, mask=mask)


def _strides(tensor):
    return (0, 0) if tensor is None else tensor.stride()


def _launch(
    order, state, basis, center, neighbor, gc=None, gn=None, primal=None, primal_basis=None
):
    edges, width = basis.shape
    channels = state.shape[1]
    pc = pn = ds = db = None
    if order != 1:
        pc = state.new_empty((edges, channels))
        pn = torch.empty_like(pc)
    if order != 0:
        ds = torch.zeros_like(state)
        db = basis.new_empty(basis.shape)
    if edges:
        # Approximately 1024 state components per tile. Neither the edge
        # count nor the number of atoms is a compile-time specialization.
        block_k = triton.next_power_of_2(width)
        block_c, full, tiled = _channel_tile(channels)
        block_e = 1024 // (block_c * block_k)
        with torch.cuda.device(state.device):
            _probe_kernel[(triton.cdiv(edges, block_e),)](
                state, basis, center, neighbor, gc, gn, ds, db,
                primal, primal_basis, pc, pn,
                edges, channels, center.stride(0), neighbor.stride(0),
                *basis.stride(), *_strides(gc), *_strides(gn), *_strides(primal_basis),
                K=width, BLOCK_K=block_k, BLOCK_E=block_e,
                BLOCK_C=block_c, FULL=full, TILED=tiled, ORDER=order,
                num_warps=4,
            )
    return pc, pn, ds, db


class _ProbeBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, basis, center, neighbor, gc, gn):
        ctx.save_for_backward(state, basis, center, neighbor, gc, gn)
        return _launch(1, state, basis, center, neighbor, gc, gn)[2:]

    @staticmethod
    def backward(ctx, dstate, dbasis):
        state, basis, center, neighbor, gc, gn = ctx.saved_tensors
        dstate = dstate.contiguous()
        if torch.is_grad_enabled():
            # Keep a differentiable adjoint if a third derivative is requested.
            ds, db = _ProbeBackward.apply(dstate, dbasis, center, neighbor, gc, gn)
            ac, an = probes(dstate, basis, center, neighbor)
            bc, bn = probes(state, dbasis, center, neighbor)
            return ds, db, None, None, ac + bc, an + bn
        dc, dn, ds, db = _launch(
            2, dstate, dbasis, center, neighbor, gc, gn, state, basis
        )
        return ds, db, None, None, dc, dn


class _Probes(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, basis, center, neighbor):
        ctx.save_for_backward(state, basis, center, neighbor)
        return _launch(0, state, basis, center, neighbor)[:2]

    @staticmethod
    def backward(ctx, gc, gn):
        ds, db = _ProbeBackward.apply(*ctx.saved_tensors, gc, gn)
        return ds, db, None, None


def _check_angular(state, basis, center, neighbor):
    if state.ndim != 3 or not state.shape[1] or state.shape[2] not in (3, 5, 7, 9):
        raise ValueError("Expected angular states [N,C,K] with C > 0 and K in 3,5,7,9.")
    if center.ndim != 1 or neighbor.shape != center.shape or basis.shape != (center.numel(), state.shape[2]):
        raise ValueError("Expected one center, neighbor and basis vector per edge.")
    if state.dtype not in (torch.float32, torch.float64) or basis.dtype != state.dtype:
        raise TypeError("Angular inputs must share a float32 or float64 dtype.")
    if any(x.dtype not in (torch.int32, torch.int64) for x in (center, neighbor)):
        raise TypeError("Edge indices must be int32 or int64.")
    if not state.is_cuda or any(x.device != state.device for x in (center, neighbor, basis)):
        raise ValueError("All angular inputs must be on the same CUDA device.")


def probes(state, basis, center, neighbor):
    """Return the two unsigned [E, C] projections without edge-state copies."""
    _check_angular(state, basis, center, neighbor)
    return _Probes.apply(state.contiguous(), basis, center, neighbor)
