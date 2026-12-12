"""Check the fused harmonic polynomial against the original Z1..Z4 tables."""

from importlib.util import find_spec
import unittest

import torch

from rune.potential.descriptor import AngularDescriptor


def _derivatives(values, unit, upstream, tangent):
    (first,) = torch.autograd.grad(values, unit, upstream, create_graph=True)
    hessian, mixed = torch.autograd.grad(first, (unit, upstream), tangent)
    return values, first, hessian, mixed


@unittest.skipUnless(
    torch.cuda.is_available() and find_spec("triton"), "requires CUDA and Triton"
)
class TritonHarmonicsTests(unittest.TestCase):
    def test_historical_basis_and_mixed_derivatives(self):
        from rune.potential._triton_harmonics import harmonics4, harmonics4_vjp

        rng = torch.Generator(device="cuda").manual_seed(817)
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                opts = dict(device="cuda", dtype=dtype)
                angular = AngularDescriptor(1, 2, 3, 4.0, 4).to(**opts)
                # Partial final tile, non-contiguous inputs and both adjoints.
                x = torch.randn(3, 137, generator=rng, **opts)
                x[:, :3] = torch.eye(3, **opts)
                x[:, 3] = 0
                unit = torch.nn.functional.normalize(x, dim=0).T.requires_grad_()
                upstream = torch.randn(
                    24, 137, generator=rng, **opts
                ).T.requires_grad_()
                tangent = torch.randn(3, 137, generator=rng, **opts).T
                args = (unit, upstream, tangent)
                ref = _derivatives(angular._compute_basis(unit, None)[:, :24], *args)
                tol = 1e-4 if dtype == torch.float32 else 1e-11
                for values in (angular._compact_basis(unit, 4), harmonics4(unit)):
                    result = _derivatives(values, *args)
                    torch.testing.assert_close(result, ref, rtol=tol, atol=tol)
                first = harmonics4_vjp(unit, upstream)
                second = torch.autograd.grad(first, (unit, upstream), tangent)
                torch.testing.assert_close(
                    (first, *second), ref[1:], rtol=tol, atol=tol
                )

    def test_finite_differences_and_empty_input(self):
        from rune.potential._triton_harmonics import harmonics4

        x = torch.tensor(
            [[0.5, -0.2, 0.9], [0.1, 0.4, -0.6]],
            device="cuda",
            dtype=torch.float64,
            requires_grad=True,
        )
        self.assertTrue(torch.autograd.gradcheck(harmonics4, (x,), fast_mode=True))
        self.assertTrue(
            torch.autograd.gradgradcheck(
                harmonics4, (x,), fast_mode=True, gen_non_contig_grad_outputs=True
            )
        )
        empty = x.new_empty((0, 3), requires_grad=True)
        values = harmonics4(empty)
        self.assertEqual(values.shape, (0, 24))
        values.sum().backward()
        self.assertEqual(empty.grad.shape, empty.shape)
