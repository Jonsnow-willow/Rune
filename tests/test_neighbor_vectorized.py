"""Check the ordered, padded neighbor tables used by the training datasets."""

import unittest
from unittest.mock import patch

import numpy as np

from rune.datasets import neighbor


def _reference(positions, cell, pbc, radial, angular, nr, na):
    """Visit images and append each atom's edges in the original scalar order."""
    positions = np.asarray(positions, dtype=np.float64)
    cell = np.asarray(cell, dtype=np.float64)
    n = len(positions)
    raw = positions[None] - positions[:, None]
    # Reciprocal lattice vectors give the inverse cell thicknesses.
    repeats = np.ceil(2 * max(radial, angular) * np.linalg.norm(np.linalg.inv(cell), axis=0))
    repeats = np.where(pbc, repeats, 1).astype(int)
    expanded = cell * repeats[:, None]
    inverse = np.linalg.inv(expanded)
    tables = [
        (np.full((n, cap), -1, np.int64), np.zeros((n, cap, 3), np.float32), [0] * n)
        for cap in (nr, na)
    ]
    for a, b, c in np.ndindex(*repeats):
        shift = a * cell[0] + b * cell[1] + c * cell[2]
        frac = (raw + shift) @ inverse
        frac[..., pbc] -= np.rint(frac[..., pbc])
        delta = frac @ expanded
        dist2 = np.einsum("ijk,ijk->ij", delta, delta)
        for cutoff, (ids, offsets, counts) in zip((radial, angular), tables):
            for i, j in zip(*np.nonzero(dist2 < cutoff**2)):
                if i == j and not (a or b or c):
                    continue
                ids[i, counts[i]] = j
                offsets[i, counts[i]] = delta[i, j] - raw[i, j]
                counts[i] += 1
    return tables[0][:2] + tables[1][:2]


class NeighborTableTests(unittest.TestCase):
    def test_triclinic_unwrapped_and_tiled(self):
        cell = np.array([[3.8, 0.0, 0.0], [0.9, 4.2, 0.0], [-1.1, 0.6, 3.2]])
        points = np.random.default_rng(42).uniform(-1, 2, (9, 3)) @ cell
        for pbc in ([True] * 3, [True, False, True]):
            for radii in ((5.4, 2.8), (2.8, 5.4), (4.1, 4.1)):
                args = (points.astype(np.float32), cell, pbc, *radii, 192, 196)
                expected = _reference(*args)
                # One tile, multiple image tiles and multiple center tiles.
                for budget in (neighbor._PAIR_BUDGET, 2 * len(points) ** 2, 4 * len(points)):
                    with self.subTest(pbc=pbc, radii=radii, budget=budget):
                        with patch.object(neighbor, "_PAIR_BUDGET", budget):
                            actual = neighbor.build_neighbor_list(*args)
                        for a, b in zip(actual, expected):
                            self.assertEqual(a.dtype, b.dtype)
                            np.testing.assert_array_equal(a, b)

    def test_self_images_strict_cutoff_and_overflow(self):
        args = ([[0, 0, 0]], np.diag([2, 0, 0]), [True, False, False], 8.0, 4.0)
        with patch.object(neighbor, "_PAIR_BUDGET", 2):
            r, ro, a, ao = neighbor.build_neighbor_list(*args, 6, 3)
            np.testing.assert_array_equal(r, [[0] * 6])
            np.testing.assert_array_equal(ro[0, :, 0], [2, 4, 6, -6, -4, -2])
            np.testing.assert_array_equal(a, [[0, 0, -1]])
            np.testing.assert_array_equal(ao[0, :, 0], [2, -2, 0])
            with self.assertRaisesRegex(ValueError, "count 6 exceeds max_neighbors=1"):
                neighbor.build_neighbor_list(*args, 1, 0)
            with self.assertRaisesRegex(ValueError, "count 2 exceeds max_neighbors=0"):
                neighbor.build_neighbor_list(*args, 6, 0)

    def test_nonperiodic_and_empty(self):
        args = (np.zeros((3, 3)), [False] * 3, 1.0, np.nextafter(1.0, 2.0), 1, 2)
        points = [[0, 0, 0], [0, 0, 0], [1, 0, 0]]
        r, ro, a, ao = neighbor.build_neighbor_list(points, *args)
        np.testing.assert_array_equal(r, [[1], [0], [-1]])
        np.testing.assert_array_equal(a, [[1, 2], [0, 2], [0, 1]])
        self.assertFalse(ro.any() or ao.any())
        empty = neighbor.build_neighbor_list(np.empty((0, 3)), *args)
        for full, zero in zip((r, ro, a, ao), empty):
            self.assertEqual(zero.shape, full[:0].shape)
            self.assertEqual(zero.dtype, full.dtype)
