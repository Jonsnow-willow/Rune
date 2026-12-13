"""Rank-local Möbius graphs with distributed communication outside capture."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from ..datasets.buckets import Bucket
from .utilis import independent_virial_components, normalized_loss


def training_buckets(
    runtime, context, plugin_identity
) -> tuple[Bucket, ...] | Literal["auto"]:
    buckets = runtime.get("cuda_graph_buckets")
    if not buckets:
        return ()
    if (
        context.device.type != "cuda"
        or runtime["gradient_accumulation_steps"] != 1
        or plugin_identity.get("reference") != "rune.potential"
    ):
        if context.is_main_process:
            print(
                "CUDA Graphs disabled. Use CUDA, rune.potential "
                "and gradient_accumulation_steps = 1. Using eager training."
            )
        return ()
    if buckets == "auto":
        return "auto"
    return tuple(tuple(bucket) for bucket in buckets)


def packed_statistics(prediction, batch):
    """Calculate the usual MAE numerators and counts without dynamic indexing."""
    size = batch["batch_size"]
    atoms = batch["n_atoms_per_structure"][:size].float()
    mask = batch["is_energy"]
    energy = (prediction["energy"][:size] / atoms - batch["energy"] / atoms).abs()
    zero = energy.new_zeros(())
    sums = [energy.masked_fill(~mask, 0).sum(), zero, zero]
    counts = [mask.sum(), zero, zero]

    if "forces" in prediction:
        valid = batch["valid_atoms"]
        forces = (prediction["forces"] - batch["forces"]).abs()
        sums[1] = forces.masked_fill(~valid[:, None], 0).sum()
        counts[1] = valid.sum() * 3

    if "virial" in prediction:
        # The matrix form avoids copying a Python list of indices during capture.
        mask = batch["is_virial"]
        pred = independent_virial_components(prediction["virial"][:size].view(-1, 3, 3))
        target = independent_virial_components(batch["virial"].view(-1, 3, 3))
        virial = (pred / atoms[:, None] - target / atoms[:, None]).abs()
        sums[2] = virial.masked_fill(~mask[:, None], 0).sum()
        counts[2] = mask.sum() * 6

    return {"sums": torch.stack(sums), "counts": torch.stack(counts).to(energy.dtype)}


@dataclass
class _CapturedStep:
    graph: torch.cuda.CUDAGraph
    inputs: dict
    statistics: dict
    gradients: tuple[torch.Tensor, ...]


class CudaGraphCache:
    """Replay forward and backward only. AdamW and the scheduler stay eager."""

    def __init__(self, model, weights, device, world_size=1):
        self.model = model
        self.named_parameters = {
            name: p for name, p in model.named_parameters() if p.requires_grad
        }
        self.parameters = tuple(self.named_parameters.values())
        self.device = device
        self.world_size = world_size
        self.weights = torch.tensor(
            weights, device=device, dtype=self.parameters[0].dtype
        )
        self.steps: dict[Bucket, _CapturedStep] = {}
        self.pin_inputs = False
        self._transfers = []

    def _backward(self, inputs, leaves):
        prediction = torch.func.functional_call(self.model, leaves, (inputs,))
        loss, statistics = self._loss(prediction, inputs)
        # Only compute local derivatives here. Accumulating into .grad would
        # fire reducer hooks during warm-up/capture but skip them on replay.
        gradients = torch.autograd.grad(loss, tuple(leaves.values()))
        return statistics, gradients

    def _loss(self, prediction, inputs):
        statistics = packed_statistics(prediction, inputs)
        loss = normalized_loss(
            statistics["sums"],
            inputs.get("global_counts", statistics["counts"]),
            self.weights,
            self.world_size,
        )
        return loss, {key: value.detach() for key, value in statistics.items()}

    def _capture(self, batch, global_counts):
        inputs = {
            key: value.to(self.device, non_blocking=True)
            for key, value in batch.items()
            if isinstance(value, torch.Tensor)
        }
        inputs["batch_size"] = batch["batch_size"]
        inputs["compute_forces"] = "forces" in inputs
        inputs["compute_virial"] = "virial" in inputs
        if global_counts is not None:
            inputs["global_counts"] = global_counts.clone()

        stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(self.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            # DDP keeps AccumulateGrad nodes on the original stream. Use fresh
            # leaves on the capture stream, aliasing live parameter storage so
            # optimizer updates are visible without recopying weights.
            leaves = {
                name: p.detach().requires_grad_()
                for name, p in self.named_parameters.items()
            }
        return self._capture_step(inputs, leaves, stream, current)

    def _capture_step(self, inputs, leaves, stream, current):
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._backward(inputs, leaves)
        current.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            statistics, gradients = self._backward(inputs, leaves)
        return _CapturedStep(graph, inputs, statistics, gradients)

    def _load_step(self, batch, global_counts):
        if self.pin_inputs:
            # Bound the number of outstanding host buffers even when workers
            # prepare batches faster than the GPU consumes them. PyTorch's
            # pinned allocator retains each buffer until its copy completes.
            if len(self._transfers) == 2:
                self._transfers.pop(0).synchronize()
            batch = {
                k: v.pin_memory() if isinstance(v, torch.Tensor) and v.device.type == "cpu" else v
                for k, v in batch.items()
            }
        # The pin-memory worker may convert tuples to lists.
        key = tuple(batch["graph_bucket"])
        if key not in self.steps:
            with torch.cuda.device(self.device):
                step = self.steps[key] = self._capture(batch, global_counts)
        else:
            step = self.steps[key]
            if ("global_counts" in step.inputs) != (global_counts is not None):
                raise ValueError("Cannot mix local and global loss counts in one graph bucket.")
            for name, dest in step.inputs.items():
                if isinstance(dest, torch.Tensor):
                    src = global_counts if name == "global_counts" else batch[name]
                    dest.copy_(src, non_blocking=True)

        if self.pin_inputs:
            self._transfers.append(torch.cuda.current_stream(self.device).record_event())
        return step

    def replay(self, batch, global_counts=None):
        step = self._load_step(batch, global_counts)
        step.graph.replay()
        return step

    def run(self, batch):
        # Single-device training can directly reuse graph-owned gradients.
        step = self.replay(batch)
        for parameter, gradient in zip(self.parameters, step.gradients):
            parameter.grad = gradient
        return step.statistics


class DistributedGraphModule(torch.nn.Module):
    """Give DDP exactly one forward and one backward per local batch.

    Return the parameters as backward targets for a replay. Passing the
    precomputed derivatives to torch.autograd.backward then runs the usual
    AccumulateGrad nodes and DDP reducer outside the graph, even when a peer
    needed an eager forward. Warm-ups only differentiate the inner module.
    """

    def __init__(self, cache):
        super().__init__()
        self.model = cache.model
        self.cache = cache

    def forward(self, batch, global_counts=None):
        if global_counts is None:
            return self.model(batch)
        step = self.cache.replay(batch, global_counts)
        return self.cache.parameters, step.gradients, step.statistics
