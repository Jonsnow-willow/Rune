"""Training acceleration policy, including fallback before the first replay."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from rune.cli.run import load_config, main
from rune.datasets.lazy_xyz import LazyDataset
from rune.runtime.checkpoint import read_checkpoint
from rune.runtime.distributed import DistributedContext
from rune.training import acceleration as policy
from test_mobius_equivariant import _model


MOBIUS = {"reference": "rune.potential"}
BASE = """[model]
plugin = "rune.potential"
[model.params]
elements = ["H"]
hidden_dim = 8
blocks = 1
ffn_dim = 16
message_layers = 0
state_l_max = 0

[data]
train_file = "in.xyz"
data_format = "lazy_xyz"
batch_size = 2
shuffle = false
"""
AUTO = '[runtime]\nacceleration = "auto"\n'


class AccelerationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = _model("cpu", hidden_dim=64, angular_channels=32)
        self.cpu = DistributedContext(0, 0, 1, "gloo", torch.device("cpu"))
        self.cuda = DistributedContext(0, 0, 1, "nccl", torch.device("cuda", 0))

    def config(self, extra=AUTO):
        (self.root / "rune.toml").write_text(BASE + extra)
        return load_config(self.root)

    def plan(self, completed=0):
        return policy.AccelerationPlan(self.model, MOBIUS, completed)

    def test_config_legacy_explicit_switches_and_conflicts(self):
        legacy = self.config("")
        self.assertFalse(legacy["runtime"]["triton_messages"])
        self.assertEqual(legacy["runtime"]["cuda_graph_buckets"], [])
        for bad in ('acceleration = true', 'acceleration = "fast"',
                    'acceleration = "off"\ntriton_descriptors = true',
                    'acceleration = "off"\ncuda_graph_buckets = "auto"'):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "acceleration"):
                self.config("[runtime]\n" + bad)
        cfg = self.config("balance_batches = false\nmmap_xyz = false\n" + AUTO +
                          "triton_messages = false\ncuda_graph_buckets = []\n")
        with patch.object(policy, "preflight", return_value={}) as probe:
            result = self.plan().configure_data(range(10000), cfg, self.cuda)
        self.assertEqual(result, ())
        probe.assert_called_once_with(
            self.model, descriptors=True, messages=False, loss=cfg["loss"]
        )
        self.assertFalse(cfg["data"]["mmap_xyz"])

    def test_off_and_cpu_reset_previous_flags(self):
        for mode in ("off", "auto"):
            with patch.object(self.model, "_supports_triton", return_value=True):
                policy.set_fusion(self.model, messages=True, descriptors=True)
            with patch.object(policy, "preflight", side_effect=AssertionError):
                cfg = self.config(AUTO.replace("auto", mode))
                self.assertFalse(self.plan().configure_data(range(1000), cfg, self.cpu))
            self.assertFalse(self.model.descriptor.angular.fused)
            self.assertFalse(self.model.descriptor.angular.compact_messages)

    def test_decide_from_remaining_full_batches_and_explicit_override(self):
        for completed, expect in ((0, True), (499, False)):
            plan = self.plan(completed)
            with patch.object(policy, "preflight", return_value={}) as probe:
                selected = plan.configure_data(range(8), self.config(), self.cuda)
            self.assertEqual(bool(selected), expect)
            self.assertEqual(probe.call_args.kwargs["messages"], expect)
            self.assertEqual(probe.call_args.kwargs["descriptors"], expect)
        cfg = self.config(AUTO + 'cuda_graph_buckets = "auto"\ntriton_messages = true\n')
        with patch.object(policy, "preflight", return_value={"messages": "compile failed"}):
            self.assertEqual(self.plan(499).configure_data(range(8), cfg, self.cuda), "auto")
        self.assertFalse(cfg["runtime"]["triton_messages"])

    def test_accumulation_disables_capture_only(self):
        cfg = self.config(AUTO + "gradient_accumulation_steps = 2\n")
        with patch.object(policy, "preflight", return_value={}):
            self.assertFalse(self.plan().configure_data(range(8), cfg, self.cuda))
        self.assertTrue(cfg["runtime"]["triton_descriptors"])

    def test_mismatched_rank_plans_rejected_before_calibration(self):
        context = DistributedContext(0, 0, 2, "gloo", torch.device("cpu"))
        peer = []

        def gather(gathered, local):
            if not peer:
                peer.append(local)
            gathered[:] = [local, peer[0]]

        with patch.object(policy.dist, "all_gather_object", side_effect=gather):
            self.plan().configure_data(range(8), self.config(), context)
            changed = self.config()
            changed["loss"]["virial"] *= 2
            logging = self.config(AUTO + "progress_log_interval = 20")
            validation = self.config()
            validation["data"]["test_file"] = "valid.xyz"
            for options, completed, size in (
                (self.config(), 0, 9), (self.config(), 500, 8),
                (self.config('[runtime]\nacceleration = "off"'), 0, 8),
                (self.config(""), 0, 8), (changed, 0, 8),
                (logging, 0, 8), (validation, 0, 8),
            ):
                with self.assertRaisesRegex(ValueError, "Ranks disagree"):
                    self.plan(completed).configure_data(range(size), options, context)
            self.model.float()
            with self.assertRaisesRegex(ValueError, "Ranks disagree"):
                self.plan().configure_data(range(8), self.config(), context)

    def test_auto_overlap_selection_and_overrides(self):
        context = DistributedContext(0, 0, 2, "nccl", torch.device("cuda", 0))
        self.model.float()

        def identical_ranks(gathered, local):
            gathered[:] = [local, local]

        def decide(extra="", batch=16, *, completed=0, virial=0.1):
            cfg = self.config(AUTO + extra)
            cfg["data"]["batch_size"] = batch
            cfg["loss"]["virial"] = virial
            plan = self.plan(completed)
            with (
                patch.object(policy.dist, "all_gather_object", side_effect=identical_ranks),
                patch.object(policy, "preflight", return_value={}),
            ):
                plan.configure_data(range(4096), cfg, context)
            return plan.overlap

        for batch in (16, 17, 32, 64, 128):
            with self.subTest(batch=batch):
                self.assertTrue(decide(batch=batch))
                self.assertFalse(decide("ddp_graph_overlap = false", batch=batch))
        self.assertFalse(decide("cuda_graph_buckets = []"))
        self.assertFalse(decide("gradient_accumulation_steps = 2"))
        self.assertTrue(decide("ddp_graph_overlap = true", batch=32))
        self.assertFalse(decide(completed=499))
        self.assertFalse(decide('cuda_graph_buckets = "auto"', batch=128, completed=499))
        self.assertFalse(decide(virial=0.0))
        self.model.double()
        self.assertFalse(decide())
        self.assertTrue(decide("ddp_graph_overlap = true"))
        self.model.float().descriptor.angular.c_table.requires_grad_(False)
        self.assertFalse(decide())
        self.assertFalse(decide("ddp_graph_overlap = true"))

    def test_cumulative_budget_and_free_memory_recheck(self):
        plan = self.plan()
        plan.configure_data(range(200), self.config(), self.cpu)
        buckets = ((8, 64, 64), (24, 128, 96))
        with patch.object(policy, "_available_budget", return_value=128 << 20):
            self.assertEqual(plan.configure_buckets(buckets, self.model.params, self.cpu),
                             buckets[:1])
        with patch.object(policy, "_available_budget", return_value=0):
            self.assertFalse(plan.can_capture(buckets[0], self.cpu.device))
        with patch.object(policy, "_available_budget", side_effect=AssertionError):
            self.assertFalse(plan.can_capture(buckets[0], self.cpu.device))
        with patch("torch.cuda.mem_get_info", return_value=(1024 << 20, 8192 << 20)):
            self.assertEqual(policy._available_budget(self.cuda.device), 0)

    def test_auto_mapping_requires_read_only_mount_and_shuffle(self):
        if not hasattr(policy.os, "ST_RDONLY"):
            self.skipTest("no read-only filesystem flag")
        source = object.__new__(LazyDataset)
        source._file = None
        source.xyz_path = self.root / "rune.toml"
        cfg = self.config()["data"]
        cfg.update(shuffle=True, lazy_threshold_mb=0)
        with patch.object(policy.os, "statvfs") as fs:
            fs.return_value.f_flag = 0
            self.assertFalse(policy._readonly_large_xyz([source], cfg))
            fs.return_value.f_flag = policy.os.ST_RDONLY
            self.assertTrue(policy._readonly_large_xyz([source], cfg))
            cfg["shuffle"] = False
            self.assertFalse(policy._readonly_large_xyz([source], cfg))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_memory_drop_before_capture_matches_unpadded_training(self):
        frames = [
            f'2\nProperties=species:S:1:pos:R:3:forces:R:3 energy={i} '
            'virial="1 2 3 2 4 5 3 5 6" pbc="F F F" Lattice="8 0 0 0 8 0 0 0 8"\n'
            f'H 0 0 0 0 0 0\nH {0.8 + i * 0.02} 0 0 0 0 0\n'
            for i in range(4)
        ]
        states = []
        for mode in ("off", "auto"):
            d = self.root / mode
            d.mkdir()
            (d / "in.xyz").write_text("".join(frames))
            options = 'cuda_graph_buckets = [[8,32,32]]\n' if mode == "auto" else ""
            text = BASE + '[optimizer]\nepochs = 1\n' + AUTO.replace("auto", mode)
            (d / "rune.toml").write_text(text + 'device = "cuda"\n' + options)
            with patch.object(policy, "_available_budget", side_effect=[1 << 30, 0]):
                with redirect_stdout(io.StringIO()):
                    main(["train", str(d)])
            cp = read_checkpoint(d / "checkpoints/last.pt", map_location="cpu")
            states.append(cp["model_state_dict"])
            report = json.loads((d / "logs/acceleration.json").read_text())
            self.assertEqual(report["last_epoch"]["eager"], 2)
            if mode == "auto":
                self.assertEqual(report["last_epoch"]["declined_on_rank_zero"], [[8, 32, 32]])
        torch.testing.assert_close(*states, atol=1e-5, rtol=1e-4)
