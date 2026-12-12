from __future__ import annotations

import numpy as np
import torch
from ase.data import atomic_numbers, chemical_symbols

from .neighbors import NeighborCache


def _pad(edges, offsets, n_atoms, capacity):
    """Restore the dense layout for callers of the lower-level builder."""
    centers, neighbors = edges
    counts = np.bincount(centers, minlength=n_atoms)
    starts = np.cumsum(counts) - counts
    slots = np.arange(centers.size) - starts[centers]
    indices = np.full((n_atoms, capacity), -1, dtype=np.int64)
    shifts = np.zeros((n_atoms, capacity, 3), dtype=np.float64)
    indices[centers, slots] = neighbors
    shifts[centers, slots] = offsets
    return indices, shifts


class BatchBuilder:
    """Convert one ASE structure directly to a Möbius inference batch."""

    def __init__(
        self,
        params: dict,
        device: torch.device,
        dtype: torch.dtype,
        *,
        skin: float = 0.0,
    ):
        self.device = device
        self.dtype = dtype
        self.elements = list(params["elements"])
        self.neighbors = NeighborCache(params, skin=skin)
        self._limits = {
            kind: int(params[f"max_neighbors_{kind}"]) for kind in ("radial", "angular")
        }
        self.z_to_type = {
            atomic_numbers[element]: type_index
            for type_index, element in enumerate(self.elements)
        }
        self._cached_numbers: tuple[int, ...] | None = None
        self._cached_types: torch.Tensor | None = None
        self._cached_counts: torch.Tensor | None = None

    def build(
        self,
        atoms,
        *,
        compute_forces: bool,
        compute_virial: bool,
        packed: bool = False,
    ) -> dict:
        """Use compact, directed edges for inference or dense lists by default."""
        types, counts = self._types_and_counts(atoms)

        def tensor(array, dtype):
            # Convert precision before copying so CUDA receives only the bytes
            # used by the model. Nonblocking copies stay on the caller's stream.
            return (
                torch.from_numpy(array)
                .to(dtype=dtype)
                .to(self.device, non_blocking=True)
            )

        batch = {
            "types": types,
            "positions": tensor(atoms.positions, self.dtype),
            "n_atoms_per_structure": counts,
            "compute_forces": bool(compute_forces),
            "compute_virial": bool(compute_virial),
        }
        if packed:
            # Avoid CUDA repeat_interleave's dynamic output size.
            batch["structure_ids"] = torch.zeros_like(types)
        for kind, (edges, offsets) in self.neighbors.get(atoms).items():
            if packed:
                batch[f"{kind}_edges"] = tensor(edges, torch.long)
            else:
                indices, offsets = _pad(edges, offsets, len(atoms), self._limits[kind])
                batch[f"{kind}_neighbors"] = tensor(indices, torch.long)
            batch[f"{kind}_offsets"] = tensor(offsets, self.dtype)
        return batch

    def _types_and_counts(self, atoms) -> tuple[torch.Tensor, torch.Tensor]:
        numbers = tuple(int(number) for number in atoms.numbers)
        if numbers == self._cached_numbers:
            assert self._cached_types is not None
            assert self._cached_counts is not None
            return self._cached_types, self._cached_counts

        missing = sorted(set(numbers).difference(self.z_to_type))
        if missing:
            symbols = [
                chemical_symbols[number]
                if 0 <= number < len(chemical_symbols)
                else f"Z{number}"
                for number in missing
            ]
            raise ValueError(
                f"Atoms contain elements not supported by this Möbius model: {symbols}. "
                f"Model elements (type-id order): {self.elements}."
            )

        self._cached_numbers = numbers
        self._cached_types = torch.tensor(
            [self.z_to_type[number] for number in numbers],
            dtype=torch.long,
            device=self.device,
        )
        self._cached_counts = torch.tensor(
            [len(numbers)], dtype=torch.long, device=self.device
        )
        return self._cached_types, self._cached_counts
