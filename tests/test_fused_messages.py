"""CUDA message kernels against PyTorch, including force-training derivatives."""

from importlib.util import find_spec
import unittest

import torch


def _probes(state, basis, center, neighbor):
    return tuple(
        (state[index] * basis[:, None]).sum(-1) for index in (center, neighbor)
    )


def _transport(mixed, basis, transport, injection, center, neighbor):
    message = (
        mixed[neighbor] * transport[..., None] + basis[:, None] * injection[..., None]
    )
    return torch.zeros_like(mixed).index_add(0, center, message)


def _scalar(values, gates, center, neighbor):
    grouped = values[neighbor].reshape(*gates.shape, -1)
    message = (grouped * gates[..., None]).flatten(1)
    return torch.zeros_like(values).index_add(0, center, message)


def _vector(source, gates, unit, center, neighbor):
    values = (source[neighbor] * gates)[..., None] * unit[:, None]
    result = source.new_zeros((source.shape[0], 32, 3))
    return result.index_add(0, center, values).transpose(1, 2)


def _cases(dtype, *, numerical=False):
    from rune.potential._triton_probes import probes
    from rune.potential._triton_scalar import scalar_message
    from rune.potential._triton_transport import transport
    from rune.potential._triton_vector import vector_message

    rng = torch.Generator(device="cuda").manual_seed(20261212)
    n, e = (3, 5) if numerical else (8, 37)
    # Duplicate pairs and self-images, a partial edge tile and an isolated atom.
    edge = torch.arange(e, device="cuda", dtype=torch.long)
    center = edge % (n - 1)
    neighbor = (3 * edge + 1 + (edge // (n - 1)) % 3) % (n - 1)

    def rand(*shape):
        return torch.randn(
            *shape, device="cuda", dtype=dtype, generator=rng, requires_grad=True
        )

    for k in (3,) if numerical else (3, 5, 7, 9):
        state, basis = rand(n, 32, k), rand(e, k)
        yield probes, _probes, k, (state, basis), center, neighbor
        yield (
            transport,
            _transport,
            k,
            (state, basis, rand(e, 32), rand(e, 32)),
            center,
            neighbor,
        )
    yield scalar_message, _scalar, None, (rand(n, 256), rand(e, 8)), center, neighbor
    yield (
        vector_message,
        _vector,
        3,
        (rand(n, 32), rand(e, 32), rand(e, 3)),
        center,
        neighbor,
    )


def _strided_like(x, rng):
    return torch.randn(*x.shape, 2, device=x.device, dtype=x.dtype, generator=rng)[
        ..., 0
    ]


def _outputs(result):
    return result if isinstance(result, tuple) else (result,)


@unittest.skipUnless(
    torch.cuda.is_available() and find_spec("triton"), "requires CUDA and Triton"
)
class FusedMessageTests(unittest.TestCase):
    def test_numerical_derivatives(self):
        # Keep the finite-difference checks small. Every order is checked below.
        for op, _, _, inputs, center, neighbor in _cases(torch.float64, numerical=True):
            with self.subTest(op=op.__name__):

                def run(*xs):
                    return op(*xs, center, neighbor)

                opts = dict(fast_mode=True, nondet_tol=1e-11, atol=1e-5, rtol=1e-4)
                self.assertTrue(torch.autograd.gradcheck(run, inputs, **opts))
                self.assertTrue(
                    torch.autograd.gradgradcheck(
                        run, inputs, gen_non_contig_grad_outputs=True, **opts
                    )
                )

    def test_outputs_and_mixed_derivatives(self):
        rng = torch.Generator(device="cuda").manual_seed(817)
        for dtype in (torch.float32, torch.float64):
            tol = 2e-5 if dtype == torch.float32 else 1e-11
            for op, ref, k, inputs, center, neighbor in _cases(dtype):
                with self.subTest(op=op.__name__, k=k, dtype=dtype):
                    actual = _outputs(op(*inputs, center, neighbor))
                    expected = _outputs(ref(*inputs, center, neighbor))
                    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
                    upstream = tuple(
                        _strided_like(y, rng).requires_grad_() for y in expected
                    )
                    first = [
                        torch.autograd.grad(out, inputs, upstream, create_graph=True)
                        for out in (actual, expected)
                    ]
                    torch.testing.assert_close(*first, rtol=tol, atol=tol)
                    # Probe each row separately, including all cross terms with
                    # upstream adjoints. Disconnected reference blocks are zero.
                    targets = inputs + upstream
                    for index, pair in enumerate(zip(*first)):
                        with self.subTest(first_input=index):
                            seed = _strided_like(pair[1], rng)
                            second = [
                                torch.autograd.grad(
                                    g,
                                    targets,
                                    seed,
                                    retain_graph=True,
                                    allow_unused=True,
                                )
                                for g in pair
                            ]
                            for x, a, b in zip(targets, *second):
                                torch.testing.assert_close(
                                    torch.zeros_like(x) if a is None else a,
                                    torch.zeros_like(x) if b is None else b,
                                    rtol=tol,
                                    atol=tol,
                                )

    def test_basis_at_and_beyond_cutoff_and_double_backward(self):
        from rune.potential._triton_basis import message_basis
        from rune.potential.descriptor import chebyshev_basis

        def evaluate(fn, r):
            values = fn(r, 6.0, 17)
            seed = torch.linspace(-1, 1, 17, device=r.device, dtype=r.dtype)
            (g,) = torch.autograd.grad((values * seed).sum(), r, create_graph=True)
            (h,) = torch.autograd.grad(g.sum(), r)
            return values, g, h

        for dtype in (torch.float32, torch.float64):
            r = torch.tensor(
                [0.0, 0.03, 0.6, 1.09, 3.5, 5.999, 6.0, 1000.0],
                device="cuda",
                dtype=dtype,
                requires_grad=True,
            )
            actual = evaluate(message_basis, r)
            expected = evaluate(chebyshev_basis, r)
            for value in actual:
                self.assertEqual(torch.count_nonzero(value[-2:]).item(), 0)
            tol = 1e-4 if dtype == torch.float32 else 1e-10
            torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
        # Choose smooth points for finite differences. At the cutoff the
        # function is C1 but has no two-sided second derivative.
        inputs = (r[1:5].detach().requires_grad_(),)

        def fn(x):
            return message_basis(x, 6.0, 17)

        self.assertTrue(torch.autograd.gradcheck(fn, inputs, fast_mode=True))
        self.assertTrue(torch.autograd.gradgradcheck(fn, inputs, fast_mode=True))

    def test_model_force_and_virial_parameter_gradients(self):
        for state_l_max in (0, 4):
            with self.subTest(state_l_max=state_l_max):
                self._check_model_gradients(state_l_max)

    def _check_model_gradients(self, state_l_max):
        from test_mobius_equivariant import _model, _batch

        model = _model(
            "cuda",
            state_l_max=state_l_max,
            hidden_dim=64,
            angular_channels=32,
            message_basis_size=17,
            has_q_123=1,
            has_q_233=1,
            has_q_134=1,
        ).train()
        batch = _batch("cuda")

        def run():
            pred = model(batch)
            y = tuple(pred[k] for k in ("energy", "forces", "virial"))
            loss = sum(v.square().mean() for v in y)
            return y, torch.autograd.grad(loss, tuple(model.parameters()))

        expected = run()
        keys = list(model.state_dict())
        self.assertTrue(model.enable_triton_messages())
        self.assertTrue(
            all(b.fuse_scalar and b.fuse_angular for b in model.message_blocks)
        )
        self.assertEqual(keys, list(model.state_dict()))
        torch.testing.assert_close(run(), expected, rtol=1e-9, atol=1e-10)


class MessageConfigTests(unittest.TestCase):
    def test_opt_in_and_cpu_fallback(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from rune.cli.run import load_config
        from test_mobius_equivariant import _model

        with TemporaryDirectory() as folder:
            p = Path(folder) / "rune.toml"
            base = '[model]\nplugin="rune.potential"\n[runtime]\n'
            p.write_text(base)
            self.assertFalse(load_config(folder)["runtime"]["triton_messages"])
            p.write_text(base + "triton_messages=true\n")
            self.assertTrue(load_config(folder)["runtime"]["triton_messages"])
            p.write_text(base + "triton_messages=1\n")
            with self.assertRaisesRegex(ValueError, "triton_messages"):
                load_config(folder)
        model = _model("cpu", hidden_dim=64, angular_channels=32)
        self.assertFalse(model.enable_triton_messages())
        self.assertFalse(
            any(b.fuse_angular or b.fuse_scalar for b in model.message_blocks)
        )

    def test_compact_angular_polynomials_and_derivatives(self):
        from test_mobius_equivariant import _model

        model = _model("cpu", has_q_123=1, has_q_233=1, has_q_134=1).float().double()
        angular = model.descriptor.angular
        vectors = torch.randn(7, 3, dtype=torch.float64, requires_grad=True)
        s = torch.randn(5, angular.n_desc, 24, dtype=torch.float64, requires_grad=True)

        def evaluate(fused):
            angular.compact_messages = fused
            values = [angular.normalized_basis(vectors, order) for order in range(1, 5)]
            values.append(angular._compute_q(s))
            first = torch.autograd.grad(
                sum(x.square().sum() for x in values), (vectors, s), create_graph=True
            )
            second = torch.autograd.grad(sum(x.sum() for x in first), (vectors, s))
            return values, first, second

        torch.testing.assert_close(
            evaluate(False), evaluate(True), atol=1e-10, rtol=1e-10
        )
