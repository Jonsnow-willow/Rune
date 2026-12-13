"""CUDA Graph configuration, loss masks and multi-bucket training checks."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from rune.cli.run import load_config, main
from rune.runtime.checkpoint import read_checkpoint
from rune.runtime.distributed import DistributedContext
from rune.training.cuda_graph import packed_statistics, training_buckets
from rune.training.potential import _batch_loss_counts


class GraphConfigTests(unittest.TestCase):
    def test_config_and_fallback(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "rune.toml"
            base = '[model]\nplugin = "rune.potential"\n[runtime]\n'
            path.write_text(base)
            self.assertEqual(
                load_config(directory)["runtime"]["cuda_graph_buckets"], []
            )
            for bad in (
                "true",
                "[1, 2, 3]",
                "[[1, 2]]",
                "[[1, 2, false]]",
                "[[0, 2, 3]]",
            ):
                path.write_text(base + f"cuda_graph_buckets = {bad}\n")
                with self.assertRaisesRegex(ValueError, "cuda_graph_buckets"):
                    load_config(directory)
            path.write_text(base + "cuda_graph_buckets = [[5, 20, 10]]\n")
            runtime = load_config(directory)["runtime"]
        plugin = {"reference": "rune.potential"}
        cuda = DistributedContext(0, 0, 1, "nccl", torch.device("cuda"))
        self.assertEqual(training_buckets(runtime, cuda, plugin), ((5, 20, 10),))
        ddp = DistributedContext(1, 1, 2, "nccl", torch.device("cuda:1"))
        self.assertEqual(training_buckets(runtime, ddp, plugin), ((5, 20, 10),))
        with redirect_stdout(StringIO()):
            for size in (1, 2):
                ctx = DistributedContext(0, 0, size, "gloo", torch.device("cpu"))
                self.assertFalse(training_buckets(runtime, ctx, plugin))
            self.assertFalse(training_buckets(runtime, cuda, {"reference": "other"}))
            runtime["gradient_accumulation_steps"] = 2
            self.assertFalse(training_buckets(runtime, cuda, plugin))

    def test_only_real_labeled_components_contribute(self):
        batch = {
            "batch_size": 2,
            "n_atoms_per_structure": torch.tensor([1, 2, 1]),
            "is_energy": torch.tensor([False, True]),
            "is_virial": torch.tensor([True, False]),
            "valid_atoms": torch.tensor([True, True, True, False]),
            "num_real_atoms": 3,
            "energy": torch.zeros(2),
            "forces": torch.zeros(4, 3),
            "virial": torch.zeros(2, 9),
        }
        prediction = {
            "energy": torch.tensor([100.0, 4.0, 200.0], requires_grad=True),
            "forces": torch.ones(4, 3, requires_grad=True),
            "virial": torch.arange(27.0).reshape(3, 9).requires_grad_(),
        }
        stats = packed_statistics(prediction, batch)
        self.assertEqual(_batch_loss_counts(batch), (1, 9, 6))
        torch.testing.assert_close(stats["sums"], torch.tensor([2.0, 9.0, 20.0]))
        torch.testing.assert_close(stats["counts"], torch.tensor([1.0, 9.0, 6.0]))
        stats["sums"].sum().backward()
        for output in prediction.values():
            self.assertEqual(output.grad[-1].count_nonzero().item(), 0)
        energy_only = packed_statistics({"energy": prediction["energy"]}, batch)
        torch.testing.assert_close(energy_only["counts"], torch.tensor([1.0, 0.0, 0.0]))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class GraphTrainingTests(unittest.TestCase):
    def test_bucket_switch_eager_tail_and_resume(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            # Small, large, overflow, small with a new atom count, short tail.
            frames = []
            for i, n in enumerate((2, 2, 3, 3, 4, 4, 2, 3, 2)):
                frames.append(
                    f"{n}\nProperties=species:S:1:pos:R:3:forces:R:3 energy={i + 1} "
                    'virial="1 2 3 2 4 5 3 5 6" pbc="F F F" '
                    'Lattice="10 0 0 0 10 0 0 0 10"\n'
                )
                for j in range(n):
                    frames.append(f"H {j * (0.75 + 0.01 * i)} {j % 2} 0 0.1 0.2 0.3\n")
            (root / "data.xyz").write_text("".join(frames))

            def train(name, buckets, resume=False):
                path = root / name
                path.mkdir(exist_ok=True)
                (path / "rune.toml").write_text(f"""[model]
plugin = "rune.potential"
[model.params]
elements = ["H"]
hidden_dim = 8
ffn_dim = 16
message_dim = 4
message_groups = 2
angular_channels = 2
message_layers = 1
state_l_max = 2
[data]
train_file = "../data.xyz"
test_file = "../data.xyz"
data_format = "lazy_xyz"
batch_size = 2
shuffle = false
num_workers = {2 if buckets else 0}
pin_memory = "auto"
[optimizer]
epochs = 1
learning_rate = 0.0001
[runtime]
device = "cuda"
gradient_clip_norm = 1.0
cuda_graph_buckets = {buckets}
""")
                args = ["train", str(path)]
                if resume:
                    args += ["--resume", "checkpoints/last.pt", "--epochs", "2"]
                with redirect_stdout(StringIO()) as log:
                    main(args)
                if buckets:
                    self.assertIn("3/5 replays, 2 eager, 2 cached", log.getvalue())
                return read_checkpoint(path / "checkpoints/last.pt", map_location="cpu")

            for resume in (False, True):
                ref = train("ref", [], resume)
                got = train("graph", [[5, 8, 8], [6, 12, 12]], resume)
                self.assertEqual(got["epoch"], 1 + resume)
                for state in got["optimizer_state_dict"]["state"].values():
                    self.assertEqual(state["step"].item(), 5 * (1 + resume))
                for term in ("train_loss", "test_loss"):
                    self.assertAlmostEqual(
                        got["metrics"][term], ref["metrics"][term], delta=1e-4
                    )
                torch.testing.assert_close(
                    got["model_state_dict"],
                    ref["model_state_dict"],
                    rtol=2e-4,
                    atol=1e-5,
                )
