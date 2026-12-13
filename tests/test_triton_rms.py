"""RMSNorm input, weight and force-loss derivatives against native PyTorch."""

from importlib.util import find_spec
import unittest

import torch


def _reference(x, w, eps):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w


@unittest.skipUnless(
    torch.cuda.is_available() and find_spec("triton"), "requires CUDA and Triton"
)
class RMSNormTests(unittest.TestCase):
    def test_numerical_derivatives(self):
        from rune.potential._triton_rms import rms_norm

        def norm(x, w):
            return rms_norm(x, w, 1e-8)

        inputs = tuple(
            torch.randn(*shape, device="cuda", dtype=torch.float64, requires_grad=True)
            for shape in ((3, 64), (64,))
        )
        self.assertTrue(torch.autograd.gradcheck(norm, inputs, fast_mode=True))
        self.assertTrue(torch.autograd.gradgradcheck(
            norm, inputs, gen_non_contig_grad_outputs=True, fast_mode=True
        ))

    def test_mixed_derivatives(self):
        from rune.potential._triton_rms import rms_norm

        rng = torch.Generator(device="cuda").manual_seed(1003)
        for dtype in (torch.float32, torch.float64):
            def rand(*shape):
                return torch.randn(
                    *shape, 2, generator=rng, dtype=dtype, device="cuda"
                )[..., 1]

            for width in (64, 128, 256):
                with self.subTest(dtype=dtype, width=width):
                    x, w, dy = rand(3, 5, width), rand(width), rand(3, 5, width)
                    x[0, 0].zero_()
                    for t in (x, w, dy):
                        t.requires_grad_()
                    vx, vw = rand(*x.shape), rand(width)

                    def run(op):
                        y = op(x, w, 1e-8)
                        first = torch.autograd.grad(y, (x, w), dy, create_graph=True)
                        second = torch.autograd.grad(first, (x, w, dy), (vx, vw))
                        return y, first, second

                    tol = 2e-5 if dtype == torch.float32 else 1e-11
                    torch.testing.assert_close(
                        run(rms_norm), run(_reference), atol=tol, rtol=tol
                    )
