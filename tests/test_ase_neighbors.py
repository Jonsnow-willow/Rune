import unittest
from unittest.mock import patch

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list

from rune.potential.interface.neighbors import NeighborCache


PARAMS = dict(
    rcut_radial=3.5,
    rcut_angular=3.0,
    max_neighbors_radial=256,
    max_neighbors_angular=256,
)
BUILD = "rune.potential.interface.neighbors.neighbor_list"


class NeighborCacheTests(unittest.TestCase):
    def assert_matches_ase(self, cache, atoms, *, ordered=False):
        pairs = cache.get(atoms)
        self.assertEqual(set(pairs), {"radial", "angular"})
        i, j, shifts = neighbor_list("ijS", atoms, PARAMS["rcut_radial"])
        offsets = shifts @ atoms.cell.array
        distances = np.linalg.norm(
            atoms.positions[j] + offsets - atoms.positions[i], axis=1
        )
        for kind, (edges, active_offsets) in pairs.items():
            keep = distances < PARAMS[f"rcut_{kind}"]
            wanted = np.column_stack((i[keep], j[keep], offsets[keep]))
            self.assertEqual(edges.shape, (2, len(wanted)))
            self.assertEqual(active_offsets.shape, (len(wanted), 3))
            self.assertEqual(edges.dtype, np.int64)
            self.assertEqual(active_offsets.dtype, np.float64)
            self.assertTrue(edges.flags.c_contiguous)
            self.assertTrue(active_offsets.flags.c_contiguous)
            self.assertTrue(np.all(np.diff(edges[0]) >= 0))
            got = np.column_stack((edges.T, active_offsets))
            if not ordered:
                got = got[np.lexsort(got.T)]
                wanted = wanted[np.lexsort(wanted.T)]
            np.testing.assert_array_equal(got, wanted)

    def test_zero_skin_preserves_ase_order_and_precision(self):
        cache = NeighborCache(PARAMS)
        atoms = Atoms(
            "HeH",
            positions=[[0, 0, 0], [1.3, -0.5, 0.1]],
            cell=[[1.934567890123, 0, 0], [0.4, 2.2, 0], [0.3, 0.7, 2.1]],
            pbc=True,
        )
        with patch(BUILD, wraps=neighbor_list) as build:
            self.assert_matches_ase(cache, atoms, ordered=True)
            self.assert_matches_ase(cache, atoms.copy(), ordered=True)
            self.assertEqual(build.call_count, 1)
            atoms.positions[0] += 0.01
            self.assert_matches_ase(cache, atoms, ordered=True)
            self.assertEqual(build.call_count, 2)

    def test_cutoffs_use_current_positions_and_rebuild_uses_original_reference(self):
        cache = NeighborCache(PARAMS, skin=1.0)
        atoms = Atoms("HH", positions=[[0, 0, 0], [3.625, 0, 0]])
        with patch(BUILD, wraps=neighbor_list) as build:
            # Enter each cutoff while both atoms move less than skin/2.
            for dx, counts in (
                (0, (0, 0)),
                (0.0625, (0, 0)),
                (0.125, (2, 0)),
                (0.3125, (2, 0)),
                (0.375, (2, 2)),
                (0.25, (2, 0)),
            ):
                atoms.positions[:, 0] = [dx, 3.625 - dx]
                result = cache.get(atoms)
                self.assertEqual(tuple(v[0].shape[1] for v in result.values()), counts)
            self.assertEqual(build.call_count, 1)
            atoms.positions[0, 0] = 0.5
            self.assert_matches_ase(cache, atoms)
            self.assertEqual(build.call_count, 2)
            cache.clear()
            self.assert_matches_ase(cache, atoms)
            self.assertEqual(build.call_count, 3)

    def test_periodic_images_wrapping_and_metadata_invalidate_candidates(self):
        cache = NeighborCache(PARAMS, skin=0.6)
        atoms = Atoms(
            "HHe",
            positions=[[8.1, -2.5, 0.4], [1.6, 0.5, 0.2]],
            cell=[[2.05, 0, 0], [0.2, 2.7, 0], [0, 0, 0]],
            pbc=(True, True, False),
        )
        with patch(BUILD, wraps=neighbor_list) as build:
            self.assert_matches_ase(cache, atoms)
            atoms.positions[1] += 0.02
            self.assert_matches_ase(cache, atoms)
            self.assertEqual(build.call_count, 1)
            atoms.wrap()
            self.assert_matches_ase(cache, atoms)
            atoms.cell[1, 0] += 0.001
            self.assert_matches_ase(cache, atoms)
            atoms.pbc[1] = False
            self.assert_matches_ase(cache, atoms)
            atoms.numbers[:] = atoms.numbers[::-1]
            self.assert_matches_ase(cache, atoms)
            del atoms[0]
            self.assert_matches_ase(cache, atoms)
            self.assertEqual(build.call_count, 6)
        self.assert_matches_ase(cache, Atoms())
        self.assert_matches_ase(cache, Atoms("H"))

    def test_capacity_applies_to_active_edges_only(self):
        atoms = Atoms("H3", positions=[[0, 0, 0], [3.56, 0, 0], [-3.56, 0, 0]])
        cache = NeighborCache(dict(PARAMS, max_neighbors_radial=1), skin=0.5)
        self.assert_matches_ase(cache, atoms)
        atoms.positions[1:, 0] = [3.49, -3.49]
        with self.assertRaisesRegex(ValueError, "Neighbor count 2 for atom 0 exceeds"):
            cache.get(atoms)
        atoms.positions[1, 0] = 3.51
        self.assert_matches_ase(cache, atoms)

    def test_periodic_self_image_exactly_at_outer_cutoff(self):
        cache = NeighborCache(PARAMS, skin=0.5)
        atoms = Atoms("H", positions=[[0.504, 0, 0]], cell=[3.5, 4, 4], pbc=True)
        self.assert_matches_ase(cache, atoms)
        atoms.positions[0, 0] = 0.515
        self.assert_matches_ase(cache, atoms)

    def test_periodic_direct_build_and_memory_bound(self):
        rng = np.random.default_rng(23)
        cache = NeighborCache(PARAMS, skin=0.4)
        with patch(BUILD, wraps=neighbor_list) as build:
            for size in (1, 8, 27):
                atoms = Atoms(
                    "H" * size,
                    scaled_positions=rng.uniform(-2, 3, (size, 3)),
                    cell=[[3.1, 0, 0], [2.4, 5.6, 0], [0.8, -1.1, 4.7]],
                    pbc=True,
                )
                self.assert_matches_ase(cache, atoms)
                atoms.positions += rng.normal(0, 0.01, (size, 3))
                self.assert_matches_ase(cache, atoms)
            self.assertEqual(build.call_count, 0)
            with patch("rune.potential.interface.neighbors._PAIR_LIMIT", 1000):
                cache.clear()
                self.assert_matches_ase(cache, atoms)
            self.assertEqual(build.call_count, 1)

    def test_invalid_limits(self):
        for skin in (-1, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "skin"):
                NeighborCache(PARAMS, skin)
        with self.assertRaisesRegex(ValueError, "positive"):
            NeighborCache(dict(PARAMS, rcut_angular=0))
        with self.assertRaisesRegex(ValueError, "positive"):
            NeighborCache(dict(PARAMS, max_neighbors_radial=0))


if __name__ == "__main__":
    unittest.main()
