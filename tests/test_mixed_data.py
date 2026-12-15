from __future__ import annotations

import errno
import mmap
import multiprocessing
import os
import pickle
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from torch.utils.data import ConcatDataset
from torch.utils.data.distributed import DistributedSampler

from rune.cli.run import load_config
from rune.datasets.balanced import BalancedDistributedSampler
from rune.datasets.data import (
    build_dataloaders, build_dataset, get_dataloader_options, get_dataset_path,
)
from rune.datasets.dataset import StructureDataset
from rune.datasets.lazy_xyz import LazyDataset
from rune.runtime.distributed import DistributedContext


class MixedDataTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)
        self.first = self.write_xyz("first/train.xyz", range(6))
        self.second = self.write_xyz("second/train.xyz", range(100, 106))
        self.params = {
            "elements": ["H"],
            "rcut_radial": 3.0,
            "rcut_angular": 3.0,
            "max_neighbors_radial": 8,
            "max_neighbors_angular": 8,
        }

    def write_xyz(self, filename, energies):
        path = self.path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(
                "1\n"
                f'Properties=species:S:1:pos:R:3:forces:R:3 energy={energy} '
                'Lattice="10 0 0 0 10 0 0 0 10" pbc="F F F"\nH 0 0 0 0 0 0\n'
                for energy in energies
            )
        )
        return path

    def config(self, *, data_format="lazy_xyz", **changes):
        data = {
            "train_file": ["first/train.xyz", str(self.second)],
            "test_file": None,
            "data_format": data_format,
            "frame_stride": 1,
            "max_train_frames": None,
            "max_test_frames": None,
            "index_dir": ".rune_index",
            "cache_index": True,
            "batch_size": 3,
            "num_workers": 0,
            "pin_memory": False,
            "shuffle": True,
        }
        data.update(changes)
        return {"data": data, "loss": {"forces": 1.0}, "runtime": {"seed": 42}}

    def test_mapped_training_uses_same_offsets_and_reopens_after_pickle(self):
        train, _ = build_dataloaders(
            self.path, self.config(mmap_xyz=True, frame_stride=2), self.params
        )
        source = train.dataset.datasets[0]
        ordinary = LazyDataset(self.first, self.params, frame_stride=2)
        self.addCleanup(source.close)
        self.addCleanup(ordinary.close)
        self.assertIsNone(source._file)
        for i in (2, 0, 1, 2):
            torch.testing.assert_close(source[i], ordinary[i], atol=0, rtol=0)
        self.assertIsInstance(source._file, mmap.mmap)
        clone = pickle.loads(pickle.dumps(source))
        self.assertIsNone(clone._file)
        with patch("rune.datasets.lazy_xyz.mmap.mmap", side_effect=OSError):
            torch.testing.assert_close(clone[0], ordinary[0], atol=0, rtol=0)
        clone.close()
        self.assertIsNone(clone._file)

    @unittest.skipUnless(hasattr(os, "pread"), "requires positional reads")
    def test_indexed_reads_use_frame_boundaries_and_preserve_samples(self):
        cfg = self.config(lazy_threshold_mb=0, test_file="first/train.xyz")
        cfg["runtime"]["acceleration"] = "auto"
        plan = Mock()
        plan.configure_data.return_value = plan.configure_buckets.return_value = ()
        train, valid = build_dataloaders(self.path, cfg, self.params, acceleration=plan)
        source = train.dataset.datasets[0]
        ordinary = valid.dataset
        self.addCleanup(source.close)
        self.addCleanup(ordinary.close)
        self.assertTrue(source.pread_xyz)
        self.assertFalse(ordinary.pread_xyz)
        with patch("os.pread", wraps=os.pread) as read:
            for i in (2, 0, 3, 2, 5, -1):
                torch.testing.assert_close(source[i], ordinary[i], atol=0, rtol=0)
            expected = [
                (int(source.offsets[i+1] - source.offsets[i]), int(source.offsets[i]))
                for i in (2, 0, 3, 2)
            ]
            self.assertEqual([call.args[1:] for call in read.call_args_list], expected)
        clone = pickle.loads(pickle.dumps(source))
        self.addCleanup(clone.close)
        self.assertIsNone(clone._file)
        with patch("os.pread", return_value=b"1\n"):
            torch.testing.assert_close(clone[1], ordinary[1], atol=0, rtol=0)
        with patch("os.pread", side_effect=OSError(errno.EIO, "device error")):
            with self.assertRaises(OSError):
                clone[1]
        with patch("os.pread", side_effect=OSError(errno.EINVAL, "unsupported")) as read:
            for i in (3, 1):
                torch.testing.assert_close(clone[i], ordinary[i], atol=0, rtol=0)
            read.assert_called_once()
            self.assertFalse(clone.pread_xyz)

    def test_indexed_reads_are_limited_to_large_shuffled_unmapped_training(self):
        plan = Mock()
        plan.configure_data.return_value = plan.configure_buckets.return_value = ()
        for change in (dict(shuffle=False), dict(frame_stride=2),
                       dict(mmap_xyz=True), dict(lazy_threshold_mb=512)):
            config = self.config(**{"lazy_threshold_mb": 0, **change})
            config["runtime"]["acceleration"] = "auto"
            train, _ = build_dataloaders(self.path, config, self.params, acceleration=plan)
            self.assertFalse(any(ds.pread_xyz for ds in train.dataset.datasets))

    def test_worker_start_method_config(self):
        path = self.path / "rune.toml"
        base = '[model]\nplugin = "rune.potential"\n[data]\n'
        cuda = DistributedContext(0, 0, 2, "nccl", torch.device("cuda"))
        cpu = DistributedContext(0, 0, 1, "gloo", torch.device("cpu"))
        path.write_text(base + "num_workers = 1\n")
        config = load_config(self.path)
        self.assertEqual(config["data"]["multiprocessing_context"], "auto")
        self.assertNotIn("multiprocessing_context", get_dataloader_options(config, cpu))
        self.assertEqual(get_dataloader_options(config, cuda)["multiprocessing_context"], "spawn")

        for method in multiprocessing.get_all_start_methods():
            with self.subTest(method=method):
                path.write_text(base + f'num_workers = 1\nmultiprocessing_context = "{method}"')
                options = get_dataloader_options(load_config(self.path), cuda)
                self.assertEqual(options["multiprocessing_context"], method)
        for value in ('"invalid"', "true", '["spawn"]'):
            path.write_text(base + f"multiprocessing_context = {value}")
            with self.assertRaisesRegex(ValueError, "data.multiprocessing_context"):
                load_config(self.path)
        with patch("multiprocessing.get_all_start_methods", return_value=["spawn"]):
            path.write_text(base + 'multiprocessing_context = "fork"')
            options = get_dataloader_options(load_config(self.path), cuda)
            self.assertNotIn("multiprocessing_context", options)
            path.write_text(base + 'num_workers = 1\nmultiprocessing_context = "fork"')
            with self.assertRaisesRegex(ValueError, "unavailable"):
                load_config(self.path)

    def test_auto_spawns_lazy_workers_for_graph_training_and_validation(self):
        # Simulate the device decision, then run the real CPU worker and collator.
        cuda = DistributedContext(0, 0, 1, "nccl", torch.device("cuda"))
        self.first.write_text(
            "2\nProperties=species:S:1:pos:R:3:forces:R:3 energy=1 "
            'Lattice="10 0 0 0 10 0 0 0 10" pbc="F F F"\n'
            "H 0 0 0 0 0 0\nH 1 0 0 0 0 0\n"
        )
        config = self.config(
            train_file="first/train.xyz", test_file="first/train.xyz", batch_size=1,
            num_workers=1, persistent_workers="auto", prefetch_factor=2,
        )
        config["loss"]["virial"] = 0.0
        bucket = (4, 8, 8)
        train, valid = build_dataloaders(
            self.path, config, self.params, cuda, graph_buckets=[bucket]
        )
        for loader in (train, valid):
            self.assertEqual(loader.multiprocessing_context.get_start_method(), "spawn")
        batch = next(iter(train))
        self.assertEqual(batch["graph_bucket"], bucket)
        torch.testing.assert_close(batch["energy"], next(iter(valid))["energy"])

    def test_graph_training_disables_only_train_pinning(self):
        context = DistributedContext(0, 0, 1, "nccl", torch.device("cuda"))
        for pin in (True, "auto", False):
            with self.subTest(pin=pin), patch("builtins.print") as report:
                config = self.config(pin_memory=pin, test_file="first/train.xyz")
                train, test = build_dataloaders(
                    self.path, config, self.params, context, graph_buckets=[(8, 16, 16)]
                )
                self.assertFalse(train.pin_memory)
                self.assertEqual(test.pin_memory, pin is not False)
                self.assertEqual(config["data"]["pin_memory"], pin)
                self.assertEqual("pin_memory" in str(report.call_args_list), pin is True)

    def test_auto_empty_calibration_keeps_ordinary_loader(self):
        # All frames have one isolated atom and no edges.
        config = self.config(pin_memory="auto")
        config["runtime"].update(cuda_graph_max_buckets=2, cuda_graph_sample_size=6)
        context = DistributedContext(0, 0, 1, "nccl", torch.device("cuda"))
        plan = Mock()
        plan.configure_data.return_value = "auto"
        plan.configure_buckets.return_value = ()
        train, _ = build_dataloaders(
            self.path, config, self.params, context, acceleration=plan
        )
        plan.configure_buckets.assert_called_once_with((), self.params, context)
        self.assertTrue(train.pin_memory)
        self.assertFalse(any(ds.compact_edges for ds in train.dataset.datasets))

    def test_resolve_data_before_calibration_and_budget_before_loader(self):
        config = self.config(pin_memory=True, train_repeats=[1, 2])
        context = DistributedContext(0, 0, 2, "nccl", torch.device("cuda"))
        candidates = ((8, 16, 16), (12, 32, 32))

        def configure(dataset, config, context):
            dataset[0]  # Open a normal reader as part of a preflight probe.
            config["data"].update(balance_batches=True, mmap_xyz=True)
            return "auto"

        def calibrate(path, config, params, dataset, files, context):
            self.assertTrue(config["data"]["balance_batches"])
            for source in dataset.datasets:
                self.assertTrue(source.mmap_xyz)
                self.assertIsNone(source._file)
                self.assertFalse(source.compact_edges)
            return candidates

        plan = Mock()
        plan.configure_data.side_effect = configure
        with patch("rune.datasets.data.automatic_buckets", side_effect=calibrate):
            for selected in ((), candidates[:1]):
                config["data"].update(balance_batches=False, mmap_xyz=False)
                plan.configure_buckets.return_value = selected
                train, _ = build_dataloaders(
                    self.path, config, self.params, context, acceleration=plan
                )
                plan.configure_buckets.assert_called_with(candidates, self.params, context)
                self.assertIsInstance(train.sampler, BalancedDistributedSampler)
                self.assertEqual(train.pin_memory, not selected)
                for source in train.dataset.datasets:
                    self.assertEqual(source.compact_edges, bool(selected))
                if selected:
                    self.assertEqual(train.collate_fn.keywords["buckets"], selected)

    @staticmethod
    def energies(dataset):
        return [float(dataset[index]["energy"]) for index in range(len(dataset))]

    def test_exact_repeats_apply_after_each_source_selection(self):
        for data_format in ("lazy_xyz", "eager"):
            with self.subTest(data_format=data_format):
                config = self.config(
                    data_format=data_format,
                    train_repeats=[1, 8],
                    frame_stride=2,
                    max_train_frames=2,
                )
                dataset = build_dataset(self.path, config, self.params, "train")
                self.assertIsInstance(dataset, ConcatDataset)
                self.assertEqual(self.energies(dataset), [0, 2] + [100, 102] * 8)
                self.assertEqual(len(dataset), 18)
                self.assertTrue(
                    all(part is dataset.datasets[1] for part in dataset.datasets[1:])
                )

    def test_lazy_sources_have_distinct_indices_with_same_basename(self):
        config = self.config()
        dataset = build_dataset(self.path, config, self.params, "train")
        first, second = dataset.datasets
        self.assertIsInstance(first, LazyDataset)
        self.assertIsInstance(second, LazyDataset)
        self.assertNotEqual(first.index_path, second.index_path)
        self.assertTrue(first.index_path.is_file())
        self.assertTrue(second.index_path.is_file())
        self.assertEqual(self.energies(dataset), list(range(6)) + list(range(100, 106)))
        reloaded = build_dataset(self.path, config, self.params, "train")
        self.assertEqual(self.energies(reloaded), self.energies(dataset))

    def test_single_file_and_single_item_list_preserve_dataset_type(self):
        for data_format, expected_type in (
            ("lazy_xyz", LazyDataset),
            ("eager", StructureDataset),
        ):
            for train_file in ("first/train.xyz", ["first/train.xyz"]):
                with self.subTest(data_format=data_format, train_file=train_file):
                    config = self.config(data_format=data_format, train_file=train_file)
                    dataset = build_dataset(self.path, config, self.params, "train")
                    self.assertIsInstance(dataset, expected_type)
                    self.assertEqual(self.energies(dataset), list(range(6)))

    def test_shuffle_visits_every_virtual_frame_and_test_is_not_repeated(self):
        config = self.config(
            train_repeats=[1, 8],
            frame_stride=2,
            max_train_frames=2,
            test_file="first/train.xyz",
            max_test_frames=1,
        )
        train_loader, test_loader = build_dataloaders(self.path, config, self.params)
        observed = Counter(
            float(energy) for batch in train_loader for energy in batch["energy"]
        )
        self.assertEqual(observed, Counter({0.0: 1, 2.0: 1, 100.0: 8, 102.0: 8}))
        self.assertEqual(len(test_loader.dataset), 1)
        self.assertIsInstance(test_loader.dataset, LazyDataset)

    def test_distributed_loader_keeps_existing_sampler_and_exact_coverage(self):
        config = self.config(train_repeats=[1, 8], max_train_frames=2)
        observed = Counter()
        for rank in range(2):
            context = DistributedContext(rank, rank, 2, "gloo", torch.device("cpu"))
            loader, _ = build_dataloaders(self.path, config, self.params, context)
            self.assertIsInstance(loader.sampler, DistributedSampler)
            loader.sampler.set_epoch(3)
            observed.update(
                float(loader.dataset[index]["energy"]) for index in loader.sampler
            )
        self.assertEqual(observed, Counter({0.0: 1, 1.0: 1, 100.0: 8, 101.0: 8}))

    def test_paths_resolve_individually(self):
        config = self.config()
        self.assertEqual(
            get_dataset_path(self.path, config, "train"), [self.first, self.second]
        )
        config["data"]["train_file"] = "first/train.xyz"
        self.assertEqual(get_dataset_path(self.path, config, "train"), self.first)
        self.assertIsNone(get_dataset_path(self.path, config, "test"))

    def test_invalid_repeat_counts_are_rejected(self):
        for repeats in ([1], [0, 1], [1, -1], [1, True], [1, 1.5], 2):
            with self.subTest(repeats=repeats):
                with self.assertRaisesRegex(ValueError, "train_repeats"):
                    build_dataset(
                        self.path,
                        self.config(train_repeats=repeats),
                        self.params,
                        "train",
                    )


if __name__ == "__main__":
    unittest.main()
