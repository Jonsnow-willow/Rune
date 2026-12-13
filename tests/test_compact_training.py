"""The lazy CUDA Graph input path must preserve directed edge order and labels."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from rune.datasets import neighbor
from rune.datasets.buckets import collate_graph_batch
from rune.datasets.data import build_dataloaders
from rune.datasets.dataset import collate_fn


class CompactTrainingTests(unittest.TestCase):
    def test_exact_neighbors_with_periodic_images_and_tiles(self):
        cell = np.array([[4.5, 0, 0], [-1.2, 3.9, 0], [0.8, 0.4, 3.1]])
        points = np.random.default_rng(42).uniform(-1, 2, (9, 3)) @ cell
        for budget in (neighbor._PAIR_BUDGET, 162, 36):
            for pbc in ([True] * 3, [False, True, False], [False] * 3):
                args = (points, cell, pbc, 3.8, 5.2, 256, 256)
                with patch.object(neighbor, "_PAIR_BUDGET", budget):
                    dense = neighbor.build_neighbor_list(*args)
                    compact = neighbor.build_neighbor_list(*args, compact=True)
                for start in (0, 2):
                    table, offsets = dense[start : start + 2]
                    edges, shifts = compact[start : start + 2]
                    i, slot = np.nonzero(table != -1)
                    self.assertEqual(edges.dtype, table.dtype)
                    self.assertEqual(shifts.dtype, offsets.dtype)
                    np.testing.assert_array_equal(edges, np.stack((i, table[i, slot])))
                    np.testing.assert_array_equal(shifts, offsets[i, slot])

    def test_empty_edges_cutoff_and_overflow(self):
        args = (np.diag([2, 0, 0]), [True, False, False], 8.0, 2.0)
        with patch.object(neighbor, "_PAIR_BUDGET", 2):
            for n in (0, 1):
                edges, _, angular, offsets = neighbor.build_neighbor_list(
                    np.zeros((n, 3)), *args, 6, 0, compact=True
                )
                self.assertEqual(edges.shape, (2, n * 6))
                self.assertEqual(angular.shape, (2, 0))
                self.assertEqual(offsets.shape, (0, 3))
            with self.assertRaisesRegex(ValueError, "count 6 exceeds max_neighbors=1"):
                neighbor.build_neighbor_list([[0, 0, 0]], *args, 1, 0, compact=True)

    def test_repeated_lazy_sources_graph_and_eager_fallback(self):
        params = dict(
            elements=["H"], rcut_radial=2.25, rcut_angular=1.5,
            max_neighbors_radial=8, max_neighbors_angular=8,
        )
        config = {
            "data": dict(
                train_file="train.xyz", train_repeats=[3], data_format="lazy_xyz",
                batch_size=2, num_workers=0, pin_memory=False, frame_stride=1,
                shuffle=False, index_dir=".rune_index", cache_index=False,
                max_train_frames=None,
            ),
            "loss": {"energy": 1.0, "forces": 1.0, "virial": 0.1},
            "runtime": {"seed": 42},
        }
        buckets = [(7, 23, 16)]
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "train.xyz").write_text(
                '2\nLattice="2 0 0 0 5 0 0 0 5" energy=0.5 '
                'virial="1 2 3 4 5 6" Properties=species:S:1:pos:R:3:forces:R:3\n'
                'H 0 0 0 0.1 0 0\nH 1 0 0 -0.1 0 0\n'
            )
            dense, _ = build_dataloaders(path, config, params)
            sample = dense.dataset[0]
            self.assertIn("radial_neighbors", sample)
            loader, _ = build_dataloaders(path, config, params, graph_buckets=buckets)
            self.assertIn("radial_edges", loader.dataset[0])
            full, tail = loader
            reference = collate_graph_batch(
                [sample, sample], buckets=buckets, params=params,
                batch_size=2, loss=config["loss"],
            )
            self.assertEqual(full["graph_bucket"], buckets[0])
            torch.testing.assert_close(full, reference, atol=0, rtol=0)
            small, _ = build_dataloaders(
                path, config, params, graph_buckets=[(4, 1, 1)]
            )
            for batch, size in ((tail, 1), (next(iter(small)), 2)):
                expected = collate_fn([sample] * size)
                for kind in ("radial", "angular"):
                    table = expected.pop(f"{kind}_neighbors")
                    rows, slots = (table != -1).nonzero(as_tuple=True)
                    expected[f"{kind}_edges"] = torch.stack((rows, table[rows, slots]))
                    offsets = expected[f"{kind}_offsets"]
                    expected[f"{kind}_offsets"] = offsets[rows, slots]
                torch.testing.assert_close(batch, expected, atol=0, rtol=0)
