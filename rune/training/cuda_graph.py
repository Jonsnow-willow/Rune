"""Single-GPU Möbius training with one lazily captured graph per shape."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..datasets.buckets import Bucket
from .utilis import independent_virial_components, normalized_loss


def training_buckets(runtime, context, plugin_identity) -> tuple[Bucket, ...]:
    buckets = runtime.get("cuda_graph_buckets")
    if not buckets:
        return ()
    if (
        context.device.type != "cuda"
        or context.is_distributed
        or runtime["gradient_accumulation_steps"] != 1
        or plugin_identity.get("reference") != "rune.potential"
    ):
        if context.is_main_process:
            print(
                "CUDA Graphs disabled. Use a single CUDA device, rune.potential "
                "and gradient_accumulation_steps = 1. Using eager training."
            )
        return ()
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
    gradients: tuple[torch.Tensor | None, ...]


class CudaGraphCache:
    """Replay forward and backward only. AdamW and the scheduler stay eager."""

    def __init__(self, model, weights, device):
        self.model = model
        self.parameters = tuple(model.parameters())
        self.device = device
        self.weights = torch.tensor(
            weights, device=device, dtype=self.parameters[0].dtype
        )
        self.steps: dict[Bucket, _CapturedStep] = {}

    def _backward(self, inputs):
        statistics = packed_statistics(self.model(inputs), inputs)
        loss = normalized_loss(statistics["sums"], statistics["counts"], self.weights)
        loss.backward()
        return {key: value.detach() for key, value in statistics.items()}

    def _capture(self, batch):
        inputs = {
            key: value.to(self.device, non_blocking=True)
            for key, value in batch.items()
            if isinstance(value, torch.Tensor)
        }
        inputs["batch_size"] = batch["batch_size"]
        inputs["compute_forces"] = "forces" in inputs
        inputs["compute_virial"] = "virial" in inputs

        stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(self.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.model.zero_grad(set_to_none=True)
                self._backward(inputs)
        current.wait_stream(stream)
        self.model.zero_grad(set_to_none=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            statistics = self._backward(inputs)
        return _CapturedStep(
            graph, inputs, statistics, tuple(p.grad for p in self.parameters)
        )

    def run(self, batch):
        # The pin-memory worker may convert tuples to lists.
        key = tuple(batch["graph_bucket"])
        if key not in self.steps:
            with torch.cuda.device(self.device):
                step = self.steps[key] = self._capture(batch)
        else:
            step = self.steps[key]
            for name, dest in step.inputs.items():
                if isinstance(dest, torch.Tensor):
                    dest.copy_(batch[name], non_blocking=True)

        # Each capture starts with grad=None. Replay overwrites that graph's
        # private buffers, even after an eager step or a switch to another shape.
        step.graph.replay()
        for parameter, gradient in zip(self.parameters, step.gradients):
            parameter.grad = gradient
        return step.statistics
