"""Compact, directed ASE neighbor lists for Möbius inference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase.neighborlist import neighbor_list


_PAIR_LIMIT = 128 * 1024


def _periodic_pairs(atoms, radius):
    """Enumerate image classes directly for small, fully periodic structures."""
    n = len(atoms)
    if not atoms.pbc.all() or not n or n * n > _PAIR_LIMIT:
        return None
    cell = atoms.cell.array
    if not atoms.cell.volume:
        return None
    inv = np.linalg.inv(cell)
    # For each pair, every image inside the sphere has fractional component
    # |f_i + shift_i| < radius * ||inv[:,i]||. In each residue class modulo
    # repeats[i] at most one integer shift can satisfy that bound.
    repeats = np.ceil((2 * radius) * np.linalg.norm(inv, axis=0))
    if np.prod(repeats) * n * n > _PAIR_LIMIT:
        return None
    images = np.indices(repeats.astype(int)).reshape(3, -1).T
    delta = atoms.positions[None, :, :] - atoms.positions[:, None, :]
    frac = (delta @ inv)[:, :, None, :] + images
    shifts = images - np.rint(frac / repeats) * repeats
    offsets = shifts.reshape(-1, 3) @ cell
    vectors = offsets.reshape(shifts.shape) + delta[:, :, None, :]
    d2 = np.einsum("...i,...i->...", vectors, vectors)
    np.fill_diagonal(d2[:, :, 0], np.inf)
    selected = np.flatnonzero(d2 < radius**2)
    edges = np.asarray(np.divmod(selected // len(images), n), dtype=np.int64)
    return edges, offsets.take(selected, axis=0)


@dataclass
class _Candidates:
    positions: np.ndarray
    cell: np.ndarray
    pbc: np.ndarray
    numbers: np.ndarray
    edges: np.ndarray
    offsets: np.ndarray

    def covers(self, atoms, skin):
        if not (
            np.array_equal(atoms.numbers, self.numbers)
            and np.array_equal(atoms.pbc, self.pbc)
            and np.array_equal(atoms.cell, self.cell)
        ):
            return False
        if skin == 0:
            # An energy query may be followed by a derivative query for the
            # exact same frame, even when reuse across frames is disabled.
            return np.array_equal(atoms.positions, self.positions)
        # Compare against the build coordinates, without minimum-image wrapping.
        # A wrapped jump also changes the image shifts stored in the list.
        delta = atoms.positions - self.positions
        moved_sq = np.einsum("ij,ij->i", delta, delta)
        return moved_sq.max(initial=0.0) < (0.5 * skin) ** 2


class NeighborCache:
    """Build once at max(cutoffs) + skin and apply the true cutoffs each call.

    Two atoms can approach by at most twice the largest absolute displacement
    since the last build. With zero skin only identical frames can reuse the list.
    """

    def __init__(self, params: dict, skin: float = 0.0):
        self._skin = float(skin)
        if not np.isfinite(self._skin) or self._skin < 0:
            raise ValueError("Neighbor skin must be finite and nonnegative.")
        self._lists = {
            kind: (float(params[f"rcut_{kind}"]), int(params[f"max_neighbors_{kind}"]))
            for kind in ("radial", "angular")
        }
        if any(not np.isfinite(r) or r <= 0 for r, _ in self._lists.values()):
            raise ValueError("Möbius radial and angular cutoffs must be positive.")
        if any(limit < 1 for _, limit in self._lists.values()):
            raise ValueError(
                "Möbius radial and angular max-neighbor counts must be positive."
            )
        self._cutoff = max(r for r, _ in self._lists.values())
        self._candidates: _Candidates | None = None

    def clear(self):
        self._candidates = None

    def _pairs(self, atoms):
        cached = self._candidates
        if cached is not None and cached.covers(atoms, self._skin):
            return cached.edges, cached.offsets
        if not len(atoms):
            self.clear()
            return np.empty((2, 0), dtype=np.int64), np.empty((0, 3))

        radius = self._cutoff + self._skin
        pairs = _periodic_pairs(atoms, radius) if self._skin else None
        cell = np.asarray(atoms.cell, dtype=np.float64)
        if pairs is None:
            # With zero skin preserve ASE's exact within-center summation order.
            i, j, shifts = neighbor_list("ijS", atoms, radius)
            edges = np.asarray((i, j), dtype=np.int64)
            offsets = np.asarray(shifts, dtype=np.float64) @ cell
        else:
            edges, offsets = pairs
        self._candidates = _Candidates(
            atoms.positions.copy(),
            cell.copy(),
            atoms.pbc.copy(),
            atoms.numbers.copy(),
            edges,
            offsets,
        )
        return edges, offsets

    def get(self, atoms) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Return int64 [2, E] edges and float64 [E, 3] offsets per cutoff."""
        edges, offsets = self._pairs(atoms)
        positions = np.asarray(atoms.positions, dtype=np.float64)
        centers = positions.take(edges[0], axis=0)
        neighbors = positions.take(edges[1], axis=0)
        vectors = neighbors + offsets
        vectors -= centers
        squared = np.einsum("ij,ij->i", vectors, vectors)
        if self._skin:
            # Restore ASE's outer cutoff before applying the model's tests.
            # At the boundary (j - i) + shift may round differently from
            # (j + shift) - i, particularly for periodic self-images.
            neighbors -= centers
            neighbors += offsets
            np.square(neighbors, out=neighbors)
            squared[np.sqrt(neighbors.sum(axis=1)) >= self._cutoff] = np.inf

        result = {}
        for kind, (radius, limit) in self._lists.items():
            selected = np.flatnonzero(squared < radius * radius)
            active = edges.take(selected, axis=1)
            counts = np.bincount(active[0])
            largest = int(counts.max(initial=0))
            if largest > limit:
                raise ValueError(
                    f"Neighbor count {largest} for atom {counts.argmax()} exceeds "
                    f"max_neighbors={limit}. Increase max_neighbors_radial "
                    "or max_neighbors_angular."
                )
            result[kind] = active, offsets.take(selected, axis=0)
        return result
