"""Angular invariants and their explicit force VJP against eager PyTorch."""

from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import torch

from rune.potential.descriptor import AngularDescriptor
from rune.potential.force import _angular_weight


def _angular(dtype):
    return AngularDescriptor(
        n_types=1, n_desc=9, k_max=2, r_c=5.0, l_max=4,
        has_q_222=1, has_q_1111=1, has_q_112=1,
    ).to(device="cuda", dtype=dtype)


def _buffers(angular):
    return angular.C3B, angular.C4B, angular.C5B, angular.C4B2


@unittest.skipUnless(
    torch.cuda.is_available() and find_spec("triton"), "requires CUDA and Triton"
)
class TritonInvariantTests(unittest.TestCase):
    def test_values_and_mixed_derivatives(self):
        from rune.potential._triton_invariants import low_order_invariants, low_order_vjp

        rng = torch.Generator(device="cuda").manual_seed(17)
        for dtype in (torch.float32, torch.float64):
            tol = 1e-5 if dtype == torch.float32 else 1e-12
            angular = _angular(dtype)
            coeffs = _buffers(angular)
            descriptor = SimpleNamespace(angular=angular, radial=SimpleNamespace(n_desc=13))
            for n in (0, 1, 17):
                with self.subTest(dtype=dtype, n=n):
                    def rand(*shape):
                        return torch.randn(*shape, generator=rng, device="cuda", dtype=dtype)

                    s = rand(n, 9, 24, 2)[..., 0].requires_grad_()
                    # A slice of the physical [radial | 10 angular groups] layout.
                    energy_grad = rand(n, 13 + 10 * 9)
                    grad = energy_grad[:, 13:13 + 7 * 9].view(n, 7, 9).transpose(1, 2)
                    grad.requires_grad_()
                    expected = angular._compute_q(s)
                    actual = low_order_invariants(s, *coeffs)
                    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
                    first = [
                        torch.autograd.grad(q, s, grad, create_graph=True)[0]
                        for q in (expected, actual)
                    ]
                    first.append(low_order_vjp(s, grad, *coeffs))
                    analytic = _angular_weight(descriptor, energy_grad, s)
                    for value in first:
                        torch.testing.assert_close(value, analytic, atol=tol, rtol=tol)
                    tangent = rand(n, 24, 9).transpose(1, 2)
                    mixed = [torch.autograd.grad(v, (s, grad), tangent) for v in first]
                    for pair in mixed[1:]:
                        torch.testing.assert_close(pair, mixed[0], atol=tol, rtol=tol)

    def test_numerical_derivatives(self):
        from rune.potential._triton_invariants import low_order_invariants

        coeffs = _buffers(_angular(torch.float64))
        s = torch.randn(2, 3, 24, dtype=torch.float64, device="cuda", requires_grad=True)

        def fn(x):
            return low_order_invariants(x, *coeffs)

        self.assertTrue(torch.autograd.gradcheck(fn, (s,), fast_mode=True))
        self.assertTrue(torch.autograd.gradgradcheck(
            fn, (s,), fast_mode=True, gen_non_contig_grad_outputs=True
        ))

    def test_zero_stride_upstream(self):
        from rune.potential._triton_invariants import low_order_invariants

        angular = _angular(torch.float64)
        s = torch.randn(4, 9, 24, device="cuda", dtype=torch.float64, requires_grad=True)
        actual = low_order_invariants(s, *_buffers(angular))
        expected = angular._compute_q(s)
        mixed = []
        for q in (expected, actual):
            g = torch.autograd.grad(q.sum(), s, create_graph=True)[0]
            mixed.append(torch.autograd.grad(g.sum(), s)[0])
        torch.testing.assert_close(*mixed, atol=1e-12, rtol=1e-12)

    def test_descriptor_and_force_with_extended_invariants(self):
        angular = AngularDescriptor(
            n_types=1, n_desc=9, k_max=2, r_c=5.0, l_max=4,
            has_q_222=1, has_q_1111=1, has_q_112=1,
            has_q_123=1, has_q_233=1, has_q_134=1,
        ).to(device="cuda", dtype=torch.float64)
        descriptor = SimpleNamespace(angular=angular, radial=SimpleNamespace(n_desc=13))
        rng = torch.Generator(device="cuda").manual_seed(9)

        def rand(*shape):
            return torch.randn(*shape, generator=rng, device="cuda", dtype=torch.float64)

        s = rand(5, 9, 24).requires_grad_()
        g = rand(5, 13 + 10 * 9).requires_grad_()
        tangent = rand(*s.shape)
        results = []
        for fused in (False, True):
            angular.fused = fused
            self.assertEqual(bool(angular.fused_invariants(s)), fused)
            q = angular._compute_q(s)
            weight = _angular_weight(descriptor, g, s)
            ds, dg = torch.autograd.grad(weight, (s, g), tangent)
            results.append((q, weight, ds, dg))
        torch.testing.assert_close(*results, atol=1e-11, rtol=1e-11)
