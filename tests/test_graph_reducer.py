"""Exercise the native DDP reducer with rank-local replay and eager fallback."""

from datetime import timedelta
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from rune.training.cuda_graph import CudaGraphCache, DistributedGraphModule


class _Energy(torch.nn.Linear):
    def forward(self, batch):
        return {"energy": super().forward(batch["x"][:, None]).flatten()}


class _CpuReplay(CudaGraphCache):
    def replay(self, batch, global_counts):
        # Use the same local derivatives as capture, without a CUDA runtime.
        leaves = {
            name: p.detach().requires_grad_()
            for name, p in self.named_parameters.items()
        }
        inputs = dict(batch, global_counts=global_counts)
        stats, gradients = self._backward(inputs, leaves)
        return SimpleNamespace(statistics=stats, gradients=gradients)


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    if sys.platform in ("darwin", "linux"):
        os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        model = _Energy(1, 1)
        with torch.no_grad():
            model.weight.fill_(1)
            model.bias.zero_()
        cache = _CpuReplay(model, [1, 0, 0], "cpu", world_size=2)
        ddp = DistributedDataParallel(DistributedGraphModule(cache))
        x = torch.arange(1, 5, dtype=torch.float32)
        target = torch.tensor([0.0, 6.0, 6.0, 0.0])
        local = slice(rank * 2, rank * 2 + 2)
        for step, replay_ranks in enumerate(((0,), (1,), (0, 1))):
            ddp.zero_grad(set_to_none=True)
            mask = torch.arange(4) != step
            batch = dict(
                x=x[local],
                energy=target[local],
                is_energy=mask[local],
                batch_size=2,
                n_atoms_per_structure=torch.ones(2, dtype=torch.long),
            )
            counts = torch.zeros(3)
            counts[0] = batch["is_energy"].sum()
            dist.all_reduce(counts)
            if rank in replay_ranks:
                parameters, gradients, _ = ddp(batch, counts)
                torch.autograd.backward(parameters, gradients)
            else:
                residual = ddp(batch)["energy"] - batch["energy"]
                (2 * residual[batch["is_energy"]].abs().sum() / counts[0]).backward()

            # The global MAE derivative at weight=1, bias=0, before sharding.
            sign = (x - target)[mask].sign()
            expected_weight = (sign * x[mask]).mean()
            torch.testing.assert_close(model.weight.grad.squeeze(), expected_weight)
            torch.testing.assert_close(model.bias.grad.squeeze(), sign.mean())
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "requires Gloo")
class GraphReducerTests(unittest.TestCase):
    def test_mixed_replay_and_eager_gradients(self):
        with TemporaryDirectory() as directory:
            rendezvous = (Path(directory).resolve() / "store").as_uri()
            torch.multiprocessing.spawn(_worker, args=(rendezvous,), nprocs=2)
