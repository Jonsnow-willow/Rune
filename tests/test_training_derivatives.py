"""Numerical and mixed derivatives used in Moon force training."""

from importlib.util import find_spec
import unittest

import torch

from rune.potential.descriptor import project_pairs


class ProjectionTests(unittest.TestCase):
    def test_outer_product_and_geometry_derivative(self):
        rows = torch.randn(5, 13, 17, dtype=torch.float64, requires_grad=True)
        basis = torch.randn(5, 17, dtype=rows.dtype)
        for geometry in (False, True):
            inputs = (rows, basis.requires_grad_(geometry)) if geometry else (rows,)

            def projection(x, b=basis):
                return project_pairs(x, b, fused=True)

            torch.testing.assert_close(
                projection(*inputs), torch.einsum("pnk,pk->pn", rows, basis)
            )
            self.assertTrue(torch.autograd.gradcheck(projection, inputs, fast_mode=True))
            self.assertTrue(torch.autograd.gradgradcheck(projection, inputs, fast_mode=True))


@unittest.skipUnless(
    torch.cuda.is_available() and find_spec("triton"), "requires CUDA and Triton"
)
class SiLUTrainingTests(unittest.TestCase):
    def test_mixed_silu_gradients(self):
        from rune.potential._triton_silu import edge_silu

        for dtype in (torch.float32, torch.float64):
            x = torch.linspace(-30, 30, 1054, device="cuda", dtype=dtype)[::2]
            x.requires_grad_()
            dy = torch.randn(527, 2, device="cuda", dtype=dtype)[:, 1].requires_grad_()
            seed = torch.randn_like(dy)

            def evaluate(op):
                y = op(x)
                (g,) = torch.autograd.grad(y, x, dy, create_graph=True)
                return y, g, torch.autograd.grad(g, (x, dy), seed)

            tol = 3e-6 if dtype == torch.float32 else 1e-12
            torch.testing.assert_close(
                evaluate(edge_silu), evaluate(torch.nn.functional.silu), atol=tol, rtol=tol
            )
        self.assertTrue(torch.autograd.gradgradcheck(edge_silu, (x,), fast_mode=True))
