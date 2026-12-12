"""Overlap the network all-reduce with the two descriptor-table VJPs."""

from dataclasses import dataclass

import torch
import torch.distributed as dist

from .cuda_graph import CudaGraphCache, _CapturedStep


@dataclass
class _SplitStep(_CapturedStep):
    table_graph: torch.cuda.CUDAGraph
    network: torch.Tensor
    tables: torch.Tensor


def _flat(gradients):
    return torch.cat([g.reshape(-1) for g in gradients])


class OverlapGraphCache(CudaGraphCache):
    """Two fixed, rank-independent gradient buckets, including on eager steps.

    DDP initializes the replicas. Its native reducer stays idle in this mode.
    Only local computations are captured, so ranks can independently miss a
    bucket or use an eager tail without changing the collective sequence.
    """

    table_names = ("descriptor.radial.c_table", "descriptor.angular.c_table")

    def __init__(self, model, weights, device, world_size):
        super().__init__(model, weights, device, world_size)
        self.network_names = tuple(
            name for name in self.named_parameters if name not in self.table_names
        )
        self.groups = (self.network_names, self.table_names)
        self.sizes = tuple(
            [self.named_parameters[name].numel() for name in group]
            for group in self.groups
        )

    def _network_vjp(self, inputs, leaves):
        prediction, rows = torch.func.functional_call(
            self.model, leaves, (inputs,), {"return_pair_rows": True}
        )
        loss, stats = self._loss(prediction, inputs)
        network = tuple(leaves[name] for name in self.network_names)
        # Both the invariant and analytical force paths reuse the same
        # per-edge rows. Stop the backward at these non-leaf tensors.
        grads = torch.autograd.grad(loss, network + rows)
        return stats, _flat(grads[:-2]), (rows, grads[-2:])

    def _table_vjp(self, leaves, boundary):
        rows, seeds = boundary
        tables = tuple(leaves[name] for name in self.table_names)
        return _flat(torch.autograd.grad(rows, tables, seeds))

    def _views(self, network, tables):
        views = {}
        for group, flat, sizes in zip(self.groups, (network, tables), self.sizes):
            for name, chunk in zip(group, flat.split(sizes)):
                views[name] = chunk.view_as(self.named_parameters[name])
        return tuple(views[name] for name in self.named_parameters)

    def _capture_step(self, inputs, leaves, stream, current):
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._table_vjp(leaves, self._network_vjp(inputs, leaves)[2])
        current.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        tail = torch.cuda.CUDAGraph()
        # Keep separate private pools alive for the entire lifetime of the
        # bucket. The second graph reads indices and seeds from the first.
        with torch.cuda.graph(graph, stream=stream):
            stats, network, boundary = self._network_vjp(inputs, leaves)
        with torch.cuda.graph(tail, stream=stream):
            tables = self._table_vjp(leaves, boundary)
        return _SplitStep(
            graph, inputs, stats, self._views(network, tables), tail, network, tables
        )

    def replay(self, batch, global_counts=None):
        """Local derivatives for validation, without averaging or changing .grad."""
        step = self._load_step(batch, global_counts)
        step.graph.replay()
        step.table_graph.replay()
        return step

    def _reduce(self, network, tables, views, tail=None):
        first = dist.all_reduce(network.div_(self.world_size), async_op=True)
        if tail is not None:
            tail.replay()
        second = dist.all_reduce(tables.div_(self.world_size), async_op=True)
        # NCCL waits order the optimizer stream after both communication
        # operations. Graph replay overwrites these buffers on the next use.
        first.wait()
        second.wait()
        for param, grad in zip(self.parameters, views):
            param.grad = grad

    def run_distributed(self, batch, global_counts):
        step = self._load_step(batch, global_counts)
        step.graph.replay()
        self._reduce(step.network, step.tables, step.gradients, step.table_graph)
        return step.statistics

    def reduce_eager(self):
        """Match the replay collectives after a local no_sync backward."""

        def gradient(name):
            p = self.named_parameters[name]
            return p.grad if p.grad is not None else torch.zeros_like(p)

        network, tables = (
            _flat(gradient(name) for name in group) for group in self.groups
        )
        self._reduce(network, tables, self._views(network, tables))
