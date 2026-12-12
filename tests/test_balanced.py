from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from ase import Atoms
from torch.utils.data import ConcatDataset, DistributedSampler

from rune.datasets.balanced import BalancedDistributedSampler, balance_indices
from rune.datasets.dataset import StructureDataset
from rune.datasets.lazy_xyz import LazyDataset


class BalancedSamplerTests(unittest.TestCase):
    def test_costs_align_with_positions_and_preserve_local_order(self):
        # The original split loads are 22 and 4, the new split gives 13 each.
        self.assertEqual(
            balance_indices([9, 0, 7, 8], [12, 1, 10, 3], 2),
            [[9, 0], [7, 8]],
        )
        # A greedy assignment would turn loads [8, 9] into [10, 7].
        self.assertEqual(
            balance_indices(torch.arange(6), [1, 3, 1, 3, 6, 3], 2),
            [[0, 2, 4], [1, 3, 5]],
        )
        self.assertEqual(balance_indices([3, 3, 1, 2], [1] * 4, 2), [[3, 1], [3, 2]])
        for indices, costs, ranks in (([1], [2], 2), ([1], [], 1), ([], [], 0)):
            with self.assertRaises(ValueError):
                balance_indices(indices, costs, ranks)

    def test_nested_repeats_preserve_each_shuffled_batch_and_padded_tail(self):
        params = dict(
            elements=["H"],
            rcut_radial=1.0,
            rcut_angular=1.0,
            max_neighbors_radial=4,
            max_neighbors_angular=4,
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "frames.xyz"
            lazy_counts, eager_counts = [9, 1, 8, 2], [5, 1]
            path.write_text(
                "".join(
                    f"{n}\nProperties=species:S:1:pos:R:3\n" + "H 0 0 0\n" * n
                    for n in lazy_counts
                )
            )
            lazy = LazyDataset(path, params)
            eager = StructureDataset(
                [
                    Atoms("H" * n, positions=[[2 * i, 0, 0] for i in range(n)])
                    for n in eager_counts
                ],
                params,
                require_forces=False,
            )
            pair = ConcatDataset([lazy, eager])
            dataset = ConcatDataset([pair, lazy, pair])
            costs = (
                (lazy_counts + eager_counts)
                + lazy_counts
                + (lazy_counts + eager_counts)
            )
            for shuffle in (False, True):
                for epoch in (0, 6):
                    self._check_epoch(dataset, costs, 3, 4, shuffle, epoch)
            # Padding can require more than one copy of the entire dataset.
            self._check_epoch(lazy, lazy_counts, 11, 2, True, 5)
            self.assertIsNone(lazy._file)

    def _check_epoch(self, dataset, costs, ranks, batch_size, shuffle, epoch):
        reference, balanced = [], []
        for rank in range(ranks):
            kwargs = dict(num_replicas=ranks, rank=rank, shuffle=shuffle, seed=71)
            baseline = DistributedSampler(dataset, **kwargs)
            sampler = BalancedDistributedSampler(
                dataset, batch_size=batch_size, **kwargs
            )
            baseline.set_epoch(epoch)
            sampler.set_epoch(epoch)
            self.assertEqual(len(sampler), len(baseline))
            reference.append(list(baseline))
            balanced.append(list(sampler))
            self.assertEqual(len(balanced[-1]), len(sampler))
            self.assertEqual(balanced[-1], list(sampler))
        order = list(chain.from_iterable(zip(*reference)))
        for i in range(0, len(reference[0]), batch_size):
            original = order[i * ranks : (i + batch_size) * ranks]
            actual = [row[i : i + batch_size] for row in balanced]
            self.assertCountEqual([x for row in actual for x in row], original)
            self.assertEqual(
                actual, balance_indices(original, [costs[x] for x in original], ranks)
            )

    def test_unshuffled_iteration_does_not_expand_the_dataset(self):
        class IndexedDataset:
            n_atoms_list = np.broadcast_to(np.int32(2), (100_000_000,))

            def __len__(self):
                return len(self.n_atoms_list)

        sampler = BalancedDistributedSampler(
            IndexedDataset(), num_replicas=4, rank=1, batch_size=3, shuffle=False
        )
        self.assertEqual(len(sampler), 25_000_000)
        self.assertEqual(list(islice(sampler, 5)), [1, 5, 9, 13, 17])


if __name__ == "__main__":
    unittest.main()
