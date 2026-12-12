"""Compare eager DDP and bucketed training with two local torchrun workers."""

import os
from itertools import chain
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from rune.cli.run import main
from rune.runtime.checkpoint import read_checkpoint
from rune.training.potential import GradientTrainer


def run_worker(args):
    """Run the real CLI and retain each rank's parameters after every update."""
    fit = GradientTrainer.fit

    def traced_fit(trainer):
        updates = []

        @torch.no_grad()
        def record(*_):
            updates.append(
                torch.nn.utils.parameters_to_vector(trainer.model.parameters())
            )

        trainer.optimizer.register_step_post_hook(record)
        model = fit(trainer)
        name = f"updates-{trainer.current_epoch}-{trainer.context.rank}.pt"
        torch.save(torch.stack(updates).cpu(), trainer.path / name)
        return model

    with patch.object(GradientTrainer, "fit", traced_fit):
        main(args)


def _torchrun(args):
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=2",
        str(Path(__file__).resolve()),
        "--worker",
        *args,
    ]


def _write_data(path):
    # DistributedSampler with shuffle=false assigns even and odd frames to
    # different ranks. Give them different force counts and label masks.
    rank0 = [2, 2, 2, 3, 3, 3, 2, 2, 2, 3]
    rank1 = [3, 3, 3, 2, 2, 2, 2, 2, 2, 2]
    frames = []
    for i, n in enumerate(chain.from_iterable(zip(rank0, rank1))):
        energy = "" if i == 2 else f"energy={i + 1}"
        virial = "" if i == 9 else 'virial="1 2 3 2 4 5 3 5 6"'
        frames.append(
            f"{n}\nProperties=species:S:1:pos:R:3:forces:R:3 {energy} {virial} "
            'pbc="F F F" Lattice="10 0 0 0 10 0 0 0 10"\n'
        )
        for j in range(n):
            frames.append(f"H {j * (0.75 + 0.01 * i)} {j % 2} 0 0.1 0.2 0.3\n")
    path.write_text("".join(frames))


def _train(path, launcher, epoch, graph_log, *, overlap=False):
    path.mkdir(exist_ok=True)
    config = """[model]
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
shuffle = false
batch_size = {batch_size}
[optimizer]
epochs = 1
learning_rate = 0.0001
[runtime]
device = "cuda"
gradient_clip_norm = 1.0
"""
    if graph_log:
        config += "cuda_graph_buckets = [[5, 8, 8], [7, 14, 14]]\n"
    if overlap:
        config += "ddp_graph_overlap = true\n"
    (path / "rune.toml").write_text(config.format(batch_size=epoch + 1))
    args = ["train", str(path)]
    if epoch == 2:
        args += ["--resume", "checkpoints/last.pt", "--epochs", "2"]
    repo = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(repo), env.get("PYTHONPATH", "")])
    result = subprocess.run(
        launcher(args),
        cwd=repo,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=240,
    )
    log = result.stdout
    if result.returncode:
        raise AssertionError(f"{path.name} epoch {epoch} failed\n{log}")
    if graph_log:
        if overlap and "DDP graph overlap enabled." not in log:
            raise AssertionError(log)
        expected = f"CUDA Graphs: {graph_log} (ranks combined)"
        assert log.count(expected) == 1, log
        print(expected, flush=True)
    else:
        assert "CUDA Graphs:" not in log, log

    saved = read_checkpoint(path / "checkpoints/last.pt", map_location="cpu")
    assert saved["epoch"] == epoch
    states = saved["optimizer_state_dict"]["state"]
    assert {entry["step"].item() for entry in states.values()} == {
        5 if epoch == 1 else 9
    }
    updates = [
        torch.load(
            path / f"updates-{epoch}-{rank}.pt", map_location="cpu", weights_only=True
        )
        for rank in range(2)
    ]
    assert updates[0].shape[0] == (5 if epoch == 1 else 4)
    assert not torch.equal(updates[0][0], updates[0][-1])
    torch.testing.assert_close(updates[0], updates[1], rtol=1e-6, atol=1e-7)
    metrics = {
        f"{split}_{term}": saved["metrics"][f"{split}_{term}"]
        for split in ("train", "test")
        for term in ("loss", "energy", "forces", "virial")
    }
    return updates[0], metrics, saved["model_state_dict"]


def check_ddp_graphs(launcher=_torchrun):
    """A test launcher accepts CLI arguments and returns a command running run_worker twice."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        _write_data(root / "data.xyz")
        # Batch size 2 hits both buckets on each rank, in different orders.
        # Resume at size 3: alternate which rank overflows, replay both, then
        # end with one short eager batch per rank.
        for epoch, graph_log in (
            (1, "10/10 replays, 0 eager, 4 cached"),
            (2, "4/8 replays, 4 eager, 2 cached"),
        ):
            eager = _train(root / "eager", launcher, epoch, None)
            for mode in ("graph", "overlap"):
                graph = _train(
                    root / mode, launcher, epoch, graph_log, overlap=mode == "overlap"
                )
                torch.testing.assert_close(graph, eager, rtol=2e-4, atol=1e-5)


class DistributedGraphTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA devices")
    def test_two_rank_bucket_switch_fallback_and_resume(self):
        check_ddp_graphs()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        run_worker(sys.argv[2:])
    else:
        unittest.main()
