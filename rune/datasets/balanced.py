"""Balance atom counts across ranks within each distributed training batch."""

from __future__ import annotations

from heapq import heappop, heappush

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DistributedSampler


def balance_indices(indices, costs, num_replicas: int) -> list[list[int]]:
    """Split one global batch into equally sized lists, in rank order.

    Costs align with positions in indices, including repeated samples. Assign
    the largest costs first to the least loaded rank with space, then restore
    input order within each rank. Retain the original strided split if the
    greedy assignment does not improve the descending list of rank loads.
    """
    if num_replicas < 1 or len(indices) % num_replicas:
        raise ValueError("Batch length must be divisible by a positive num_replicas.")
    if len(indices) != len(costs):
        raise ValueError("indices and costs must have the same length.")
    indices = np.asarray(indices, dtype=np.int64).tolist()
    costs = np.asarray(costs).tolist()
    ranks = range(num_replicas)
    capacity = len(indices) // num_replicas
    original = [sum(costs[r::num_replicas]) for r in ranks]
    if capacity > 1 and min(original) != max(original):
        groups = [[] for _ in ranks]
        loads = [0] * num_replicas
        available = [(0, rank) for rank in ranks]
        for position in sorted(range(len(costs)), key=costs.__getitem__, reverse=True):
            load, rank = heappop(available)
            groups[rank].append(position)
            loads[rank] = load + costs[position]
            if len(groups[rank]) < capacity:
                heappush(available, (loads[rank], rank))
        if sorted(loads, reverse=True) < sorted(original, reverse=True):
            return [[indices[i] for i in sorted(group)] for group in groups]
    return [indices[r::num_replicas] for r in ranks]


def _atom_counts(dataset, indices):
    """Gather only this batch's metadata, keeping repeated datasets shared."""
    if isinstance(dataset, ConcatDataset):
        ends = dataset.cumulative_sizes
        sources = np.searchsorted(ends, indices, side="right")
        counts = np.empty(len(indices), dtype=np.int64)
        for source in np.unique(sources):
            mask = sources == source
            start = ends[source - 1] if source else 0
            counts[mask] = _atom_counts(dataset.datasets[source], indices[mask] - start)
        return counts
    if hasattr(dataset, "n_atoms_list"):
        counts = dataset.n_atoms_list
        if isinstance(counts, np.ndarray):
            return counts[indices]
        return [counts[i] for i in indices]
    if hasattr(dataset, "data"):
        return [dataset.data[i]["n_atoms"] for i in indices]
    raise TypeError("Atom balancing requires indexed or precomputed atom counts.")


class BalancedDistributedSampler(DistributedSampler):
    """DistributedSampler with drop_last=False and fixed local batch sizes."""

    def __init__(
        self, dataset, *, num_replicas, rank, batch_size, shuffle=True, seed=0
    ):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        super().__init__(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=False,
        )
        self.batch_size = batch_size

    def __iter__(self):
        size = len(self.dataset)
        width = self.batch_size * self.num_replicas
        order = None
        if self.shuffle:
            # Match DistributedSampler's RNG exactly. The NumPy view shares
            # storage with randperm and only one global batch becomes a list.
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            order = torch.randperm(size, generator=generator, device="cpu").numpy()
        for start in range(0, self.total_size, width):
            stop = min(start + width, self.total_size)
            indices = np.arange(start, stop)
            if stop > size:
                # Repeat the shuffled prefix, even when size < num_replicas.
                indices %= size
            if order is not None:
                indices = order[indices]
            costs = _atom_counts(self.dataset, indices)
            yield from balance_indices(indices, costs, self.num_replicas)[self.rank]
