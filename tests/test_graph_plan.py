import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from rune.cli.run import load_config
from rune.datasets.balanced import BalancedDistributedSampler
from rune.datasets.data import _build_sampler, build_dataloaders
from rune.datasets.graph_plan import automatic_buckets, _shapes
from rune.runtime.distributed import DistributedContext
from rune.training.cuda_graph import training_buckets


class GraphPlanTests(unittest.TestCase):
    def test_cli_and_distributed_sampler(self):
        with TemporaryDirectory() as folder:
            file = Path(folder) / "rune.toml"
            base = '[model]\nplugin = "rune.potential"\n'
            for field in (
                "[data]\nbalance_batches = 1",
                "[runtime]\ncuda_graph_sample_size = false",
                "[runtime]\ncuda_graph_max_buckets = 0",
                '[runtime]\ncuda_graph_buckets = "invalid"',
            ):
                file.write_text(base + field)
                with self.assertRaises(ValueError):
                    load_config(folder)
            file.write_text(base + '[runtime]\ncuda_graph_buckets = "auto"')
            runtime = load_config(folder)["runtime"]
        ctx = DistributedContext(0, 0, 2, "nccl", torch.device("cuda"))
        plugin = {"reference": "rune.potential"}
        self.assertEqual(training_buckets(runtime, ctx, plugin), "auto")
        sampler = _build_sampler(range(8), ctx, "train", True, 1, balance_batch_size=2)
        self.assertIsInstance(sampler, BalancedDistributedSampler)
        self.assertNotIsInstance(
            _build_sampler(range(8), ctx, "test", False, 1), BalancedDistributedSampler
        )
        self.assertIsNone(
            _build_sampler(range(8), None, "train", True, 1, balance_batch_size=2)
        )

    def test_calibrate_pack_and_resume(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "rune.toml").write_text(
                '[model]\nplugin="rune.potential"\n[data]\ntrain_file=["train.xyz"]\n'
                'data_format="lazy_xyz"\ntrain_repeats=[2]\nbatch_size=2\n'
                '[loss]\nforces=0\nvirial=0\n[runtime]\ncuda_graph_buckets="auto"\n'
                "cuda_graph_max_buckets=2\ncuda_graph_sample_size=3\n"
            )
            (path / "train.xyz").write_text(
                '2\nLattice="5 0 0 0 5 0 0 0 5" energy=1 Properties=species:S:1:pos:R:3\nH 0 0 0\nH 0.5 0 0\n' * 3
            )
            params = dict(
                elements=["H"],
                rcut_radial=1.0,
                rcut_angular=1.0,
                max_neighbors_radial=4,
                max_neighbors_angular=4,
            )
            config = load_config(path)
            config["data"]["test_file"] = None
            before = random.getstate(), torch.get_rng_state()

            def load():
                return build_dataloaders(path, config, params, graph_buckets="auto")[0]

            loader = load()
            self.assertEqual(before[0], random.getstate())
            self.assertTrue(torch.equal(before[1], torch.get_rng_state()))
            self.assertIsNone(loader.dataset.datasets[0]._file)
            plan = path / "logs" / "cuda_graph_buckets.json"
            record = json.loads(plan.read_text())
            self.assertEqual(record["sampled_frames"], 3)
            self.assertLessEqual(len(record["buckets"]), 2)
            self.assertIn(list(next(iter(loader))["graph_bucket"]), record["buckets"])
            config["runtime"]["resume"] = "last.pt"
            with patch("rune.datasets.graph_plan._shapes", wraps=_shapes) as sampling:
                load()
                sampling.assert_not_called()
                config["data"]["batch_size"] = 1
                load()
                sampling.assert_called_once()

    def test_sequential_groups_and_failed_calibration(self):
        ds = [
            dict(
                n_atoms=n,
                radial_neighbors=torch.zeros(n, 1),
                angular_neighbors=torch.zeros(n, 2),
            )
            for n in [1, 2, 9, 8]
        ]
        settings = dict(
            shuffle=False,
            seed=42,
            batch_size=2,
            world_size=2,
            sample_size=4,
            balance_batches=True,
        )
        rows, count = _shapes(ds, settings)
        self.assertEqual(count, 4)
        self.assertEqual(rows.tolist(), [[10, 10, 20], [10, 10, 20]])
        ctx = DistributedContext(0, 0, 2, "gloo", torch.device("cpu"))
        with (
            patch(
                "rune.datasets.graph_plan._calibrate",
                side_effect=ValueError("invalid frame"),
            ),
            patch("rune.datasets.graph_plan.dist.broadcast_object_list") as broadcast,
        ):
            with self.assertRaisesRegex(RuntimeError, "invalid frame"):
                automatic_buckets(".", {}, {}, ds, [], ctx)
            broadcast.assert_called_once()
