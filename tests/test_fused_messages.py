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
    grouped = values[neighbor].reshape(*gates.shape, values.shape[1] // gates.shape[1])
    message = (grouped * gates[..., None]).flatten(1)
    return torch.zeros_like(values).index_add(0, center, message)


def _vector(source, gates, unit, center, neighbor):
    values = (source[neighbor] * gates)[..., None] * unit[:, None]
    result = source.new_zeros((source.shape[0], source.shape[1], 3))
    return result.index_add(0, center, values).transpose(1, 2)


def _cases(dtype, *, numerical=False):
    from rune.potential._triton_probes import probes
    from rune.potential._triton_scalar import scalar_message
    from rune.potential._triton_transport import transport
    from rune.potential._triton_vector import vector_message

    rng = torch.Generator(device="cuda").manual_seed(20261212)
    n = 3 if numerical else 8

    def rand(*shape):
        return torch.randn(
            *shape, device="cuda", dtype=dtype, generator=rng, requires_grad=True
        )

    # Exercise the full set of orders at the three reference widths and a
    # single order elsewhere to bound the number of cold Triton compilations.
    if numerical:
        cases = [(15, 5), (32, 5)]
    else:
        widths = (1, 8, 16, 24, 31, 32, 33, 48, 64, 65, 96, 128)
        cases = [(7, 0), (63, 1)] + [(c, 37) for c in widths]
    for c, e in cases:
        # Duplicate pairs and self-images, an incomplete edge tile, an isolated
        # atom and both index sizes. Odd widths also exercise unaligned rows.
        edge = torch.arange(e, device="cuda", dtype=torch.int32 if c % 2 else torch.int64)
        center = edge % (n - 1)
        neighbor = (3 * edge + 1 + (edge // (n - 1)) % 3) % (n - 1)
        orders = (3,) if c == 32 else (9,)
        if not numerical and c in (32, 48, 64):
            orders = (3, 5, 7, 9)
        for k in orders:
            state, basis = rand(n, c, k), rand(e, k)
            gates = rand(e, c), rand(e, c)
            if c == 65:
                # Real layers split the basis and gates into views per order.
                basis = rand(e, k + 1)[:, 1:]
                gates = rand(e, 2 * c).split(c, dim=-1)
            yield probes, _probes, k, (state, basis), center, neighbor
            yield transport, _transport, k, (state, basis, *gates), center, neighbor
        yield scalar_message, _scalar, None, (rand(n, 8 * c), rand(e, 8)), center, neighbor
        yield (
            vector_message, _vector, 3,
            (rand(n, c), rand(e, c), rand(e, 3)), center, neighbor,
        )


def _strided_like(x, rng):
    if x.shape[0] == 1:
        # Expanded adjoints from a sum have zero strides.
        return torch.randn((), device=x.device, dtype=x.dtype, generator=rng).expand_as(x)
    return torch.randn(*x.shape, 2, device=x.device, dtype=x.dtype, generator=rng)[
        ..., 0
    ]


def _outputs(result):
    return result if isinstance(result, tuple) else (result,)


@unittest.skipUnless(
    torch.cuda.is_available() and find_spec("triton"), "requires CUDA and Triton"
)
class FusedMessageTests(unittest.TestCase):
    def setUp(self):
        if torch.version.hip or torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("requires NVIDIA SM80 or newer")

    def test_numerical_derivatives(self):
        # Keep the finite-difference checks small. Every order is checked below.
        for op, _, _, inputs, center, neighbor in _cases(torch.float64, numerical=True):
            with self.subTest(op=op.__name__, shape=tuple(inputs[0].shape)):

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
                with self.subTest(
                    op=op.__name__, k=k, dtype=dtype, shape=tuple(inputs[0].shape)
                ):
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
        # Vary scalar group width independently of the angular width.
        for order, channels, width, layers in (
            (0, 32, 32, 2), (0, 24, 12, 1), (0, 64, 24, 2),
            (4, 32, 32, 2), (4, 48, 32, 2), (4, 64, 32, 2),
            (2, 33, 17, 3), (3, 65, 48, 1), (5, 17, 12, 1), (1, 131, 7, 1),
            (0, 11, 256, 1),
        ):
            with self.subTest(
                order=order, channels=channels, group_width=width, layers=layers
            ):
                self._check_model_gradients(order, channels, width, layers)

    def _check_model_gradients(self, state_l_max, channels, width, layers):
        from test_mobius_equivariant import _model, _batch

        model = _model(
            "cuda",
            state_l_max=state_l_max,
            l_max=max(4, state_l_max),
            message_cutoff=3.0,
            hidden_dim=2 * width,
            angular_channels=channels,
            message_layers=layers,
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

    def test_graph_replay_and_optimizer_updates_match_eager(self):
        import copy

        from rune.training.cuda_graph import CudaGraphCache
        from test_graph_overlap import _sample
        from test_mobius_equivariant import _model

        for order, depth, channels, smooth in (
            (0, 0, 32, False), (4, 0, 32, False), (0, 2, 24, False),
            (4, 2, 32, False), (4, 2, 48, False), (4, 2, 64, False),
            (0, 2, 32, True), (4, 2, 32, True),
        ):
            with self.subTest(order=order, layers=depth, channels=channels, smooth=smooth):
                model = _model(
                    "cuda", hidden_dim=64, state_l_max=order, message_layers=depth,
                    angular_channels=channels, has_q_112=1, l_max_5body=1,
                    smooth_message_cutoff=smooth,
                ).train()
                eager = copy.deepcopy(model)
                self.assertTrue(model.enable_triton_descriptors())
                if depth:
                    self.assertTrue(model.enable_triton_messages())
                    self.assertTrue(all(b.fuse_angular for b in model.message_blocks))
                cache = CudaGraphCache(model, [1, 1, 0.1], torch.device("cuda"))
                optimizers = [
                    torch.optim.AdamW(m.parameters(), lr=1e-4) for m in (eager, model)
                ]
                for scale in (1.0, 0.97, 0.99):
                    batch = _sample(model, scale)
                    # A uniform MAE seed can cancel the entire force gradient.
                    batch["forces"][::2].neg_()
                    inputs = {
                        k: v.cuda() if torch.is_tensor(v) else v for k, v in batch.items()
                    }
                    for optimizer in optimizers:
                        optimizer.zero_grad(set_to_none=True)
                    loss, expected = cache._loss(eager(inputs), inputs)
                    loss.backward()
                    actual = cache.run(batch)
                    torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-9)
                    torch.testing.assert_close(
                        [p.grad for p in model.parameters()],
                        [p.grad for p in eager.parameters()],
                        rtol=1e-8, atol=1e-9,
                    )
                    for optimizer in optimizers:
                        optimizer.step()
                    torch.testing.assert_close(
                        model.state_dict(), eager.state_dict(), rtol=1e-8, atol=1e-9
                    )
                self.assertEqual(len(cache.steps), 1)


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
