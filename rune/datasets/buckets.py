"""Pack a collated CPU batch into fixed-size tensors for CUDA Graph replay."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .dataset import collate_fn


Bucket = tuple[int, int, int]


def collate_graph_batch(items, *, buckets, params, batch_size, loss):
    """Pack in DataLoader workers before pinning. Keep one signature per bucket."""
    batch = collate_fn(items)
    if (
        len(items) != batch_size
        or "energy" not in batch
        or (loss["forces"] and "forces" not in batch)
        or (loss["virial"] and "virial" not in batch)
    ):
        return batch
    result = pack_graph_batch(batch, buckets, params)
    if result is None:
        return batch
    bucket, packed = result
    packed["graph_bucket"] = bucket
    # Labels for disabled derivatives may be present on only some batches.
    if not loss["forces"]:
        packed.pop("forces", None)
    if not loss["virial"]:
        packed.pop("virial", None)
        packed.pop("is_virial", None)
    return packed


def _edge_data(batch, kind):
    offsets = batch[f"{kind}_offsets"]
    if f"{kind}_edges" in batch:
        centers, neighbors = batch[f"{kind}_edges"]
        return centers, neighbors, offsets
    # nonzero visits slots in the same row-major order as the dense mask in
    # Descriptor._pair_geometry, including repeated periodic images.
    table = batch[f"{kind}_neighbors"]
    centers, slots = (table != -1).nonzero(as_tuple=True)
    return centers, table[centers, slots], offsets[centers, slots]


def pack_graph_batch(
    batch: dict, buckets: Sequence[Bucket], params: dict
) -> tuple[Bucket, dict] | None:
    """Use the first fitting (real atoms, radial edges, angular edges) bucket.

    The last structure contains all padding, including one reserved atom even
    at exact atom capacity. Structure labels and batch_size cover only the
    real structures. Return None for an eager fallback without changing batch.
    """
    n = batch["types"].shape[0]
    if not any(n <= capacity for capacity, _, _ in buckets):
        return None

    radial = _edge_data(batch, "radial")
    angular = _edge_data(batch, "angular")
    nr, na = radial[0].numel(), angular[0].numel()
    if not nr or not na:
        return None
    for atom_cap, radial_cap, angular_cap in buckets:
        if n <= atom_cap and nr <= radial_cap and na <= angular_cap:
            break
    else:
        return None

    size = atom_cap + 1
    counts = batch["n_atoms_per_structure"]
    with_dummy = torch.cat((counts, counts.new_tensor([size - n])))
    packed = {
        "batch_size": batch.get("batch_size", counts.numel()),
        "n_atoms_per_structure": with_dummy,
        "structure_ids": torch.repeat_interleave(with_dummy, output_size=size),
        "valid_atoms": torch.arange(size, device=counts.device) < n,
        "num_real_atoms": n,
    }
    for name in ("energy", "is_energy", "virial", "is_virial"):
        if name in batch:
            packed[name] = batch[name]
    for name in ("types", "positions", "forces"):
        if name in batch:
            values = batch[name]
            padded = values.new_zeros((size, *values.shape[1:]))
            padded[:n] = values
            packed[name] = padded

    for kind, capacity, (centers, neighbors, offsets) in (
        ("radial", radial_cap, radial),
        ("angular", angular_cap, angular),
    ):
        length = centers.numel()
        edges = centers.new_empty((2, capacity))
        shifts = offsets.new_zeros((capacity, 3))
        edges[0, :length] = centers
        edges[1, :length] = neighbors
        shifts[:length] = offsets
        if length < capacity:
            # Nonzero periodic self-images at the cutoff avoid singular
            # directions and cannot interact with any real atom.
            dummy = n + torch.arange(capacity - length, device=centers.device) % (
                size - n
            )
            edges[:, length:] = dummy
            shifts[length:, 0] = params[f"rcut_{kind}"]
        packed[f"{kind}_edges"] = edges
        packed[f"{kind}_offsets"] = shifts

    return (atom_cap, radial_cap, angular_cap), packed


def unpack_graph_batch(packed: dict) -> dict:
    """Drop the disconnected padding if a planned capture is no longer safe."""
    batch = dict(packed)
    n = batch.pop("num_real_atoms")
    for key in ("graph_bucket", "valid_atoms", "structure_ids"):
        batch.pop(key)
    batch["n_atoms_per_structure"] = packed["n_atoms_per_structure"][:-1]
    for key in ("types", "positions", "forces"):
        if key in batch:
            batch[key] = batch[key][:n]
    for kind in ("radial", "angular"):
        edges = packed[f"{kind}_edges"]
        real = edges[0] < n
        batch[f"{kind}_edges"] = edges[:, real]
        batch[f"{kind}_offsets"] = packed[f"{kind}_offsets"][real]
    return batch
