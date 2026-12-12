"""Raw Möbius harmonics through order four, including force-loss derivatives."""

import torch
import triton
import triton.language as tl


@triton.jit
def _harmonics(
    Unit, Grad, Tangent, Out, DX, n, ORDER: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < n
    x = tl.load(Unit + row * 3, valid, other=0.0)
    y = tl.load(Unit + row * 3 + 1, valid, other=0.0)
    z = tl.load(Unit + row * 3 + 2, valid, other=0.0)
    zero = tl.full((BLOCK,), 0.0, x.dtype)
    one = zero + 1.0

    # Real and imaginary components of (x + i*y)^m.
    r2, i2 = x * x - y * y, x * y + y * x
    r3, i3 = r2 * x - i2 * y, r2 * y + i2 * x
    re = (one, x, r2, r3, r3 * x - i3 * y)
    im = (zero, y, i2, i3, r3 * y + i3 * x)
    z2 = z * z
    z3 = z2 * z
    z4 = z3 * z
    # Z_COEFF_DATA in (l,m) order, followed by the two z derivatives.
    # fmt: off
    polar = (
        z, one,
        -1.0 + 3.0*z2, z, one,
        -3.0*z + 5.0*z3, -1.0 + 5.0*z2, z, one,
        3.0 - 30.0*z2 + 35.0*z4, -3.0*z + 7.0*z3, -1.0 + 7.0*z2, z, one,
    )
    dp = (
        one, zero,
        6.0*z, one, zero,
        -3.0 + 15.0*z2, 10.0*z, one, zero,
        -60.0*z + 140.0*z3, -3.0 + 21.0*z2, 14.0*z, one, zero,
    )
    ddp = (
        zero, zero,
        6.0*one, zero, zero,
        30.0*z, 10.0*one, zero, zero,
        -60.0 + 420.0*z2, 42.0*z, 14.0*one, zero, zero,
    )
    # fmt: on
    if ORDER == 2:
        u = tl.load(Tangent + row * 3, valid, other=0.0)
        v = tl.load(Tangent + row * 3 + 1, valid, other=0.0)
        w = tl.load(Tangent + row * 3 + 2, valid, other=0.0)
    gx, gy, gz = zero, zero, zero
    for degree in tl.static_range(1, 5):
        for m in tl.static_range(0, degree + 1):
            # Keep tuple indices as compile-time expressions on Triton 2.x.
            p = polar[degree * (degree + 1) // 2 - 1 + m]
            dz = dp[degree * (degree + 1) // 2 - 1 + m]
            slot = row * 24 + degree * degree - 1
            if m > 0:
                slot = slot + (2 * m - 1)
            a, b = re[m], im[m]
            if ORDER == 0:
                tl.store(Out + slot, a * p, valid)
                if m > 0:
                    tl.store(Out + slot + 1, b * p, valid)
            else:
                gr = tl.load(Grad + slot, valid, other=0.0)
                gi = zero
                if m > 0:
                    gi = tl.load(Grad + slot + 1, valid, other=0.0)
                # For complex powers, d/dy = i*d/dx and dyy = -dxx.
                ax, bx = zero, zero
                if m > 0:
                    ax, bx = m * re[m - 1], m * im[m - 1]
                q = gr * a + gi * b
                qx = gr * ax + gi * bx
                qy = gi * ax - gr * bx
                if ORDER == 1:
                    gx = gx + p * qx
                    gy = gy + p * qy
                    gz = gz + dz * q
                else:
                    # Compute the Hessian-vector product and J times the
                    # tangent directly, without writing per-edge Jacobians.
                    qxx, qxy = zero, zero
                    if m > 1:
                        axx = m * (m - 1) * re[m - 2]
                        bxx = m * (m - 1) * im[m - 2]
                        qxx = gr * axx + gi * bxx
                        qxy = gi * axx - gr * bxx
                    ddz = ddp[degree * (degree + 1) // 2 - 1 + m]
                    dw = w * dz
                    gx = gx + p * (u * qxx + v * qxy) + dw * qx
                    gy = gy + p * (u * qxy - v * qxx) + dw * qy
                    gz = gz + dz * (u * qx + v * qy) + w * ddz * q
                    tl.store(Out + slot, p * (u * ax - v * bx) + dw * a, valid)
                    if m > 0:
                        tl.store(Out + slot + 1, p * (u * bx + v * ax) + dw * b, valid)
    if ORDER > 0:
        tl.store(DX + row * 3, gx, valid)
        tl.store(DX + row * 3 + 1, gy, valid)
        tl.store(DX + row * 3 + 2, gz, valid)


def _launch(order, unit, grad=None, tangent=None):
    n = unit.shape[0]
    out = unit.new_empty((n, 24)) if order != 1 else None
    dx = torch.empty_like(unit) if order else None
    if n:
        with torch.cuda.device(unit.device):
            _harmonics[(triton.cdiv(n, 128),)](
                unit, grad, tangent, out, dx, n, order, 128
            )
    return dx, out


class _Adjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, unit, grad):
        ctx.save_for_backward(unit, grad)
        return _launch(1, unit, grad)[0]

    @staticmethod
    def backward(ctx, tangent):
        return _launch(2, *ctx.saved_tensors, tangent.contiguous())


class _Harmonics(torch.autograd.Function):
    @staticmethod
    def forward(ctx, unit):
        ctx.save_for_backward(unit)
        return _launch(0, unit)[1]

    @staticmethod
    def backward(ctx, grad):
        return _Adjoint.apply(*ctx.saved_tensors, grad.contiguous())


def _check_unit(unit):
    if unit.ndim != 2 or unit.shape[1] != 3:
        raise ValueError("Expected [E,3] directions.")
    if not unit.is_cuda or unit.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected float32 or float64 CUDA directions.")


def harmonics4(unit):
    """Evaluate the 24 unscaled order 1..4 components for CUDA [E,3] vectors."""
    _check_unit(unit)
    return _Harmonics.apply(unit.contiguous())


def harmonics4_vjp(unit, grad):
    """Contract [E,24] adjoints with the raw harmonic Jacobian, returning [E,3]."""
    _check_unit(unit)
    if (
        grad.shape != (unit.shape[0], 24)
        or grad.device != unit.device
        or grad.dtype != unit.dtype
    ):
        raise ValueError(
            "Expected [E,24] adjoints matching direction dtype and device."
        )
    return _Adjoint.apply(unit.contiguous(), grad.contiguous())
