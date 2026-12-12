from __future__ import annotations

import unittest

import torch

from rune.datasets.buckets import pack_graph_batch
from rune.datasets.dataset import collate_fn


class GraphBucketTests(unittest.TestCase):
    def setUp(self):
        self.params = {"rcut_radial": 4.5, "rcut_angular": 3.25}
        # A dimer followed by a single atom with two periodic images. The
        # missing labels and nonconsecutive slots must survive compaction.
        self.batch = collate_fn(
            [
                {
                    "n_atoms": 2,
                    "types": torch.tensor([1, 0]),
                    "positions": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
                    "forces": torch.ones(2, 3),
                    "energy": torch.tensor(7.0),
                    "radial_neighbors": torch.tensor([[1, -1, -1], [-1, 0, -1]]),
                    "radial_offsets": torch.zeros(2, 3, 3),
                    "angular_neighbors": torch.tensor([[1], [0]]),
                    "angular_offsets": torch.zeros(2, 1, 3),
                },
                {
                    "n_atoms": 1,
                    "types": torch.tensor([2]),
                    "positions": torch.tensor([[1.0, 1.0, 1.0]]),
                    "forces": torch.full((1, 3), 2.0),
                    "virial": torch.arange(9, dtype=torch.float32),
                    "radial_neighbors": torch.tensor([[0, -1, 0]]),
                    "radial_offsets": torch.tensor(
                        [[[4.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-4.0, 0.0, 0.0]]]
                    ),
                    "angular_neighbors": torch.tensor([[-1]]),
                    "angular_offsets": torch.zeros(1, 1, 3),
                },
            ]
        )

    def test_first_fitting_bucket_preserves_real_atoms_edges_and_labels(self):
        buckets = [(2, 9, 7), (5, 3, 7), (5, 9, 1), (5, 9, 7), (3, 4, 2)]
        key, packed = pack_graph_batch(self.batch, buckets, self.params)
        self.assertEqual(key, (5, 9, 7))
        self.assertEqual(packed["batch_size"], 2)
        self.assertEqual(packed["n_atoms_per_structure"].tolist(), [2, 1, 3])
        self.assertEqual(packed["structure_ids"].dtype, torch.long)
        self.assertEqual(packed["structure_ids"].tolist(), [0, 0, 1, 2, 2, 2])
        self.assertEqual(packed["valid_atoms"].dtype, torch.bool)
        self.assertEqual(packed["valid_atoms"].tolist(), [True] * 3 + [False] * 3)
        for name in ("energy", "is_energy", "virial", "is_virial"):
            torch.testing.assert_close(packed[name], self.batch[name])
        for name in ("types", "positions", "forces"):
            torch.testing.assert_close(packed[name][:3], self.batch[name])
            self.assertEqual(packed[name][3:].count_nonzero().item(), 0)
        for kind, length, cap in (("radial", 4, 9), ("angular", 2, 7)):
            neighbors = self.batch[f"{kind}_neighbors"]
            mask = neighbors != -1
            expected_centers = torch.arange(3)[:, None].expand_as(neighbors)[mask]
            edges = packed[f"{kind}_edges"]
            shifts = packed[f"{kind}_offsets"]
            self.assertNotIn(f"{kind}_neighbors", packed)
            self.assertEqual(edges.shape, (2, cap))
            self.assertEqual(edges.dtype, torch.long)
            self.assertEqual(shifts.shape, (cap, 3))
            torch.testing.assert_close(edges[0, :length], expected_centers)
            torch.testing.assert_close(edges[1, :length], neighbors[mask])
            torch.testing.assert_close(
                shifts[:length], self.batch[f"{kind}_offsets"][mask]
            )
            dummy = edges[:, length:]
            torch.testing.assert_close(dummy[0], dummy[1])
            self.assertTrue(((dummy >= 3) & (dummy < 6)).all())
            self.assertTrue((shifts[length:, 0] == self.params[f"rcut_{kind}"]).all())
            self.assertEqual(shifts[length:, 1:].count_nonzero().item(), 0)

    def test_exact_capacity_reserves_dummy_and_keeps_absent_labels_absent(self):
        del self.batch["forces"]
        key, packed = pack_graph_batch(self.batch, [[3, 4, 2]], self.params)
        self.assertEqual(key, (3, 4, 2))
        self.assertNotIn("forces", packed)
        self.assertEqual(packed["structure_ids"].tolist(), [0, 0, 1, 2])
        self.assertEqual(packed["radial_edges"].tolist(), [[0, 1, 2, 2], [1, 0, 2, 2]])
        self.assertEqual(packed["angular_edges"].tolist(), [[0, 1], [1, 0]])

    def test_no_fit_or_empty_edges_fall_back_without_truncating(self):
        for buckets in ([], [(2, 4, 2)], [(3, 3, 2)], [(3, 4, 1)]):
            self.assertIsNone(pack_graph_batch(self.batch, buckets, self.params))
        for name in ("angular_neighbors", "radial_neighbors"):
            batch = {**self.batch, name: torch.full_like(self.batch[name], -1)}
            self.assertIsNone(pack_graph_batch(batch, [(3, 4, 2)], self.params))
        self.assertEqual(self.batch["n_atoms_per_structure"].tolist(), [2, 1])
        self.assertEqual(self.batch["radial_neighbors"][-1].tolist(), [2, -1, 2])


if __name__ == "__main__":
    unittest.main()
