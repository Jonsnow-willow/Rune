"""Seven low-order angular invariants for L_max=4, including force training.

One thread owns a complete row of 24 moments. The four quadratic invariants
are diagonal. Only the first eight moments enter the 222, 1111 and 112 terms.
The same VJP is used for the energy backward and the explicit force path.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _jac222(C, d, e, f, g, h, u, v, w, x, y):
    # Bilinear extension B of the quadratic gradient. B(s,s) = grad(q);
    # B(s,t) + B(t,s) = Hessian(q) @ t, without subtractive cancellation.
    c0, c1, c2 = tl.load(C), tl.load(C + 1), tl.load(C + 2)
    c3, c4 = tl.load(C + 3), tl.load(C + 4)
    return (
        3.0 * c0 * d * u + c1 * (e * v + f * w) + c2 * (g * x + h * y),
        2.0 * c1 * d * v - 2.0 * c3 * g * v + c4 * f * y,
        2.0 * c1 * d * w + 2.0 * c3 * g * w + c4 * e * y,
        2.0 * c2 * d * x + c3 * (f * w - e * v),
        2.0 * c2 * d * y + c4 * e * w,
    )


@triton.jit
def _jac112(C, a, b, c, d, g, u, v, w, x, y, z, t):
    # First factor uses (a,b,c,d,g), second uses (a,b,c,d,e,f,h).
    c0, c1, c2 = tl.load(C), tl.load(C + 1), tl.load(C + 2)
    c3, c4 = tl.load(C + 3), tl.load(C + 4)
    return (
        2.0 * c0 * a * x + c1 * (b * y + c * z),
        c1 * a * y + 2.0 * c2 * d * v + 2.0 * c3 * g * v + c4 * c * t,
        c1 * a * z + 2.0 * c2 * d * w - 2.0 * c3 * g * w + c4 * b * t,
        c0 * a * u + c2 * (b * v + c * w),
        c1 * a * v,
        c1 * a * w,
        c3 * (b * v - c * w),
        c4 * b * w,
    )


@triton.jit
def _invariants_kernel(
    S, C3, C4, C5, C42, Grad, Tangent, Q, DS,
    rows, channels, stride_n, stride_c, stride_q,
    ORDER: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = row < rows
    i = 24 * row
    j = 7 * row
    # The force path takes a transposed slice of the energy gradient.
    k = row // channels * stride_n + row % channels * stride_c
    a = tl.load(S + i, mask, other=0.0)
    b = tl.load(S + i + 1, mask, other=0.0)
    c = tl.load(S + i + 2, mask, other=0.0)
    d = tl.load(S + i + 3, mask, other=0.0)
    e = tl.load(S + i + 4, mask, other=0.0)
    f = tl.load(S + i + 5, mask, other=0.0)
    g = tl.load(S + i + 6, mask, other=0.0)
    h = tl.load(S + i + 7, mask, other=0.0)
    p, r = a * a, b * b + c * c
    c0, c1, c2 = tl.load(C5), tl.load(C5 + 1), tl.load(C5 + 2)
    if ORDER == 0:
        q222 = (
            tl.load(C4) * d * d * d
            + tl.load(C4 + 1) * d * (e * e + f * f)
            + tl.load(C4 + 2) * d * (g * g + h * h)
            + tl.load(C4 + 3) * g * (f * f - e * e)
            + tl.load(C4 + 4) * e * f * h
        )
        q1111 = c0 * p * p + c1 * p * r + c2 * r * r
        q112 = (
            tl.load(C42) * a * a * d
            + tl.load(C42 + 1) * a * (b * e + c * f)
            + tl.load(C42 + 2) * d * r
            + tl.load(C42 + 3) * g * (b * b - c * c)
            + tl.load(C42 + 4) * b * c * h
        )
        tl.store(Q + j + 4, q222, mask)
        tl.store(Q + j + 5, q1111, mask)
        tl.store(Q + j + 6, q112, mask)
    else:
        u3, u4, u5, u6, u7 = _jac222(C4, d, e, f, g, h, d, e, f, g, h)
        w0, w1, w2, w3, w4, w5, w6, w7 = _jac112(
            C42, a, b, c, d, g, a, b, c, d, e, f, h
        )
        dp, dr = 2.0 * c0 * p + c1 * r, c1 * p + 2.0 * c2 * r
        v0, v1, v2 = 2.0 * a * dp, 2.0 * b * dr, 2.0 * c * dr
        if ORDER == 2:
            # The two derivatives of J(s)^T grad are J(s) tangent (w.r.t.
            # grad) and the weighted Hessian-vector product (w.r.t. s).
            ta = tl.load(Tangent + i, mask, other=0.0)
            tb = tl.load(Tangent + i + 1, mask, other=0.0)
            tc = tl.load(Tangent + i + 2, mask, other=0.0)
            td = tl.load(Tangent + i + 3, mask, other=0.0)
            te = tl.load(Tangent + i + 4, mask, other=0.0)
            tf = tl.load(Tangent + i + 5, mask, other=0.0)
            tg = tl.load(Tangent + i + 6, mask, other=0.0)
            th = tl.load(Tangent + i + 7, mask, other=0.0)
            ju = u3 * td + u4 * te + u5 * tf + u6 * tg + u7 * th
            jv = v0 * ta + v1 * tb + v2 * tc
            jw = (w0 * ta + w1 * tb + w2 * tc + w3 * td
                  + w4 * te + w5 * tf + w6 * tg + w7 * th)
            tl.store(Q + j + 4, ju, mask)
            tl.store(Q + j + 5, jv, mask)
            tl.store(Q + j + 6, jw, mask)

            x3, x4, x5, x6, x7 = _jac222(C4, d, e, f, g, h, td, te, tf, tg, th)
            y3, y4, y5, y6, y7 = _jac222(C4, td, te, tf, tg, th, d, e, f, g, h)
            u3, u4, u5, u6, u7 = x3 + y3, x4 + y4, x5 + y5, x6 + y6, x7 + y7
            x0, x1, x2, x3, x4, x5, x6, x7 = _jac112(
                C42, a, b, c, d, g, ta, tb, tc, td, te, tf, th
            )
            y0, y1, y2, y3, y4, y5, y6, y7 = _jac112(
                C42, ta, tb, tc, td, tg, a, b, c, d, e, f, h
            )
            w0, w1, w2, w3 = x0 + y0, x1 + y1, x2 + y2, x3 + y3
            w4, w5, w6, w7 = x4 + y4, x5 + y5, x6 + y6, x7 + y7
            tp, tr = 2.0 * a * ta, 2.0 * (b * tb + c * tc)
            tdp, tdr = 2.0 * c0 * tp + c1 * tr, c1 * tp + 2.0 * c2 * tr
            v0 = 2.0 * (ta * dp + a * tdp)
            v1 = 2.0 * (tb * dr + b * tdr)
            v2 = 2.0 * (tc * dr + c * tdr)
            a, b, c, d, e, f, g, h = ta, tb, tc, td, te, tf, tg, th

        g1 = tl.load(Grad + k, mask, other=0.0)
        g2 = tl.load(Grad + k + stride_q, mask, other=0.0)
        gu = tl.load(Grad + k + 4 * stride_q, mask, other=0.0)
        gv = tl.load(Grad + k + 5 * stride_q, mask, other=0.0)
        gw = tl.load(Grad + k + 6 * stride_q, mask, other=0.0)
        tl.store(DS + i, 2.0 * tl.load(C3) * a * g1 + gv * v0 + gw * w0, mask)
        tl.store(DS + i + 1, 4.0 * tl.load(C3 + 1) * b * g1 + gv * v1 + gw * w1, mask)
        tl.store(DS + i + 2, 4.0 * tl.load(C3 + 2) * c * g1 + gv * v2 + gw * w2, mask)
        tl.store(DS + i + 3, 2.0 * tl.load(C3 + 3) * d * g2 + gu * u3 + gw * w3, mask)
        tl.store(DS + i + 4, 4.0 * tl.load(C3 + 4) * e * g2 + gu * u4 + gw * w4, mask)
        tl.store(DS + i + 5, 4.0 * tl.load(C3 + 5) * f * g2 + gu * u5 + gw * w5, mask)
        tl.store(DS + i + 6, 4.0 * tl.load(C3 + 6) * g * g2 + gu * u6 + gw * w6, mask)
        tl.store(DS + i + 7, 4.0 * tl.load(C3 + 7) * h * g2 + gu * u7 + gw * w7, mask)

    # m=0 has half the weight of the other components. L=1,2 have
    # already accumulated their VJP into the mixed terms above.
    for ell in tl.static_range(1, 5):
        if ORDER != 1 or ell > 2:
            total = tl.full((BLOCK,), 0.0, a.dtype)
            if ORDER != 0 and ell > 2:
                adjoint = tl.load(Grad + k + (ell - 1) * stride_q, mask, other=0.0)
            for m in tl.static_range(0, 2 * ell + 1):
                index = ell * ell - 1 + m
                coeff = tl.load(C3 + index)
                if m != 0:
                    coeff = 2.0 * coeff
                if ORDER != 1:
                    value = tl.load(S + i + index, mask, other=0.0)
                    if ORDER == 0:
                        total += coeff * value * value
                    else:
                        direction = tl.load(Tangent + i + index, mask, other=0.0)
                        total += 2.0 * coeff * value * direction
                if ORDER != 0 and ell > 2:
                    if ORDER == 1:
                        direction = tl.load(S + i + index, mask, other=0.0)
                    tl.store(DS + i + index, 2.0 * coeff * direction * adjoint, mask)
            if ORDER != 1:
                tl.store(Q + j + (ell - 1), total, mask)


def _launch(order, s, c3, c4, c5, c42, grad=None, tangent=None):
    q = None if order == 1 else s.new_empty((*s.shape[:-1], 7))
    ds = None if order == 0 else s.new_empty(s.shape)
    rows = s.numel() // 24
    if rows:
        channels, strides = 1, (0, 0, 0)
        if grad is not None:
            if grad.ndim != 3:
                grad = grad.reshape(rows, 1, 7)
            channels, strides = grad.shape[1], grad.stride()
        with torch.cuda.device(s.device):
            _invariants_kernel[(triton.cdiv(rows, 32),)](
                s, c3, c4, c5, c42, grad, tangent, q, ds, rows, channels,
                *strides, ORDER=order, BLOCK=32, num_warps=1,
            )
    return q, ds


class _VJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s, c3, c4, c5, c42, grad):
        ctx.save_for_backward(s, c3, c4, c5, c42, grad)
        return _launch(1, s, c3, c4, c5, c42, grad)[1]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, tangent):
        dg, ds = _launch(2, *ctx.saved_tensors, tangent.contiguous())
        return ds, None, None, None, None, dg


class _Invariants(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s, c3, c4, c5, c42):
        ctx.save_for_backward(s, c3, c4, c5, c42)
        return _launch(0, s, c3, c4, c5, c42)[0]

    @staticmethod
    def backward(ctx, grad):
        ds = _VJP.apply(*ctx.saved_tensors, grad)
        return ds, None, None, None, None


def _check(s, c3, c4, c5, c42, grad=None):
    if s.ndim < 1 or s.shape[-1] != 24:
        raise ValueError("Expected 24 moments per row.")
    if not s.is_cuda or s.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected float32 or float64 CUDA moments.")
    for coeff, size in zip((c3, c4, c5, c42), (24, 5, 3, 5)):
        if (coeff.numel() < size or not coeff.is_contiguous() or coeff.requires_grad
                or coeff.device != s.device or coeff.dtype != s.dtype):
            raise ValueError("Expected matching, contiguous, fixed descriptor buffers.")
    if grad is not None and (
        grad.shape != (*s.shape[:-1], 7) or grad.dtype != s.dtype or grad.device != s.device
    ):
        raise ValueError("Expected a matching gradient for seven invariants per row.")


def low_order_invariants(s, c3, c4, c5, c42):
    """Return [..., 7] in descriptor order: L=1..4, 222, 1111, 112."""
    _check(s, c3, c4, c5, c42)
    return _Invariants.apply(s.contiguous(), c3, c4, c5, c42)


def low_order_vjp(s, grad, c3, c4, c5, c42):
    """Contract the seven-invariant Jacobian with the energy gradient."""
    _check(s, c3, c4, c5, c42, grad)
    return _VJP.apply(s.contiguous(), c3, c4, c5, c42, grad)
