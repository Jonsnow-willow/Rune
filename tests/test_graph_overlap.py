"""Check both sides of the descriptor gradient boundary and graph replay."""

from importlib.util import find_spec
from datetime import timedelta
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist

from rune.cli.run import load_config
from rune.datasets.buckets import pack_graph_batch
from rune.datasets.dataset import collate_fn
from rune.training.graph_overlap import OverlapGraphCache
from rune.training.potential import GradientTrainer
from test_mobius_equivariant import _batch, _geometry_reference, _model


def _sample(model, factor=1.0):
    sample = _batch("cpu")
    sample["positions"] *= factor
    batch = collate_fn(
        [
            dict(
                sample,
                n_atoms=4,
                energy=torch.tensor(2.5),
                forces=torch.ones(4, 3, dtype=torch.float64),
                virial=torch.ones(9, dtype=torch.float64),
            )
        ]
    )
    bucket, packed = pack_graph_batch(batch, [(7, 32, 32)], model.params)
    return dict(packed, graph_bucket=bucket)


def _leaves(cache):
    return {k: p.detach().requires_grad_() for k, p in cache.named_parameters.items()}


def _model_and_cache(device):
    model = _model(
        device,
        l_max_5body=1,
        has_q_112=1,
        has_q_123=1,
        has_q_233=1,
        has_q_134=1,
        hidden_dim=64,
        angular_channels=32,
        basis_size_radial=16,
        basis_size_angular=12,
        message_basis_size=17,
    ).train()
    cache = OverlapGraphCache(model, [1, 1, 0.1], torch.device(device), 2)
    return model, cache


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    if sys.platform in ("darwin", "linux"):
        os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        model, cache = _model_and_cache("cpu")
        ddp = torch.nn.parallel.DistributedDataParallel(model, broadcast_buffers=False)
        for step, replay in enumerate(((0,), (1,), (0, 1), ())):
            ddp.zero_grad(set_to_none=True)
            inputs = _sample(model, 0.95 + 0.02 * rank + 0.005 * step)
            inputs["is_energy"].fill_(rank == step % 2)
            inputs["global_counts"] = torch.tensor([1, 24, 12])
            _, local = cache._backward(inputs, _leaves(cache))
            expected = torch.cat([v.flatten() for v in local]) / 2
            dist.all_reduce(expected)
            if rank in replay:
                # Execute the two local derivatives without CUDA capture.
                leaves = _leaves(cache)
                _, network, boundary = cache._network_vjp(inputs, leaves)
                tables = cache._table_vjp(leaves, boundary)
                cache._reduce(network, tables, cache._views(network, tables))
            else:
                with ddp.no_sync():
                    loss, _ = cache._loss(ddp(inputs), inputs)
                    loss.backward()
                cache.reduce_eager()
            got = torch.cat([p.grad.flatten() for p in cache.parameters])
            torch.testing.assert_close(got, expected, rtol=1e-10, atol=1e-11)
    finally:
        dist.destroy_process_group()


class OverlapTests(unittest.TestCase):
    def test_split_label_counts_without_pinned_storage(self):
        _, cache = _model_and_cache("cpu")
        batch = dict(
            energy=torch.zeros(2), is_energy=torch.tensor([False, True]),
            forces=torch.zeros(12, 3), num_real_atoms=7,
            virial=torch.zeros(2, 9), is_virial=torch.tensor([True, True]),
        )
        peer = torch.tensor([2., 6., 0.])
        ctx = SimpleNamespace(all_reduce_sum=lambda values: values.add_(peer))
        trainer = SimpleNamespace(graphs=cache, device="cpu", context=ctx)
        with patch.object(torch, "tensor", side_effect=AssertionError("unexpected host tensor")):
            counts = GradientTrainer._global_loss_counts(trainer, [batch])
        torch.testing.assert_close(counts, torch.tensor([3., 27., 12.]))

    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(), "requires Gloo"
    )
    def test_eager_and_split_share_collectives(self):
        with TemporaryDirectory() as folder:
            rendezvous = (Path(folder).resolve() / "store").as_uri()
            torch.multiprocessing.spawn(_worker, args=(rendezvous,), nprocs=2)

    def test_optional_flags(self):
        with TemporaryDirectory() as folder:
            path = Path(folder, "rune.toml")
            base = '[model]\nplugin = "rune.potential"\n[runtime]\n'
            for key in ("triton_descriptors", "ddp_graph_overlap"):
                path.write_text(base)
                self.assertFalse(load_config(folder)["runtime"][key])
                path.write_text(base + key + " = 1\n")
                with self.assertRaisesRegex(ValueError, key):
                    load_config(folder)
        model, _ = _model_and_cache("cpu")
        self.assertFalse(model.enable_triton_descriptors())

    def test_split_matches_full_vjp(self):
        model, cache = _model_and_cache("cpu")
        for forces, virial in (
            (True, True),
            (True, False),
            (False, True),
            (False, False),
        ):
            batch = dict(
                _sample(model),
                compute_forces=forces,
                compute_virial=virial,
                global_counts=torch.tensor([2, 27, 12]),
            )
            if not forces:
                del batch["forces"]
            if not virial:
                del batch["virial"]
            ref = cache._backward(batch, _leaves(cache))
            params = _leaves(cache)
            stats, net, boundary = cache._network_vjp(batch, params)
            tables = cache._table_vjp(params, boundary)
            torch.testing.assert_close(
                (stats, cache._views(net, tables)), ref, rtol=1e-10, atol=1e-11
            )
            self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_cubic_force_weights_after_dtype_roundtrip(self):
        from rune.potential.force import _angular_weight

        model, _ = _model_and_cache("cpu")
        model.float().double()
        angular = model.descriptor.angular
        angular.compact_messages = True
        s = torch.randn(7, angular.n_desc, 24, dtype=torch.float64, requires_grad=True)
        q = angular._compute_q(s)
        seed = torch.randn_like(q)
        (reference,) = torch.autograd.grad(q, s, seed)
        g = torch.cat(
            (s.new_zeros(7, model.n_desc_radial), seed.transpose(1, 2).flatten(1)), 1
        )
        torch.testing.assert_close(
            _angular_weight(model.descriptor, g, s), reference, rtol=1e-12, atol=1e-12
        )

    @unittest.skipUnless(
        torch.cuda.is_available() and find_spec("triton"), "requires CUDA"
    )
    def test_analytical_forces_against_geometry_autograd(self):
        model, _ = _model_and_cache("cuda")
        sample = _batch("cuda")

        def derivatives(y):
            values = tuple(y[k] for k in ("energy", "forces", "virial"))
            loss = sum(x.square().mean() for x in values)
            return values, torch.autograd.grad(loss, tuple(model.parameters()))

        # Independent position/strain AD through the unfused energy, including
        # the parameter derivatives of both force and virial losses.
        ref = derivatives(_geometry_reference(model, sample, create_graph=True))
        self.assertTrue(model.enable_triton_descriptors())
        torch.testing.assert_close(
            derivatives(model(sample)), ref, rtol=1e-8, atol=1e-9
        )
        self.assertTrue(model.enable_triton_messages())
        torch.testing.assert_close(
            derivatives(model(sample)), ref, rtol=1e-8, atol=1e-9
        )

    @unittest.skipUnless(
        torch.cuda.is_available() and find_spec("triton"), "requires CUDA"
    )
    def test_two_graphs_replay_with_updated_parameters_and_counts(self):
        model, cache = _model_and_cache("cuda")
        self.assertTrue(model.enable_triton_messages())
        self.assertTrue(model.enable_triton_descriptors())
        for iteration in range(3):
            raw = _sample(model, 1.0 - iteration * 0.04)
            if iteration == 1:
                raw["types"][:4] = torch.tensor([1, 1, 0, 0])
            counts = torch.tensor([2, 27 + iteration, 12], device="cuda")
            inputs = {k: v.cuda() if torch.is_tensor(v) else v for k, v in raw.items()}
            inputs.update(
                global_counts=counts, compute_forces=True, compute_virial=True
            )
            ref = cache._backward(inputs, _leaves(cache))
            step = cache.replay(raw, counts)
            torch.testing.assert_close(
                (step.statistics, step.gradients), ref, rtol=1e-8, atol=1e-9
            )
            with torch.no_grad():
                for p, g in zip(cache.parameters, step.gradients):
                    p.add_(g, alpha=-1e-4)
        self.assertEqual(len(cache.steps), 1)
        with self.assertRaisesRegex(ValueError, "global loss counts"):
            cache.replay(raw)
