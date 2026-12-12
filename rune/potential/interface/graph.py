"""Bounded CUDA Graph replay for one ASE structure at a time."""

import torch


_KINDS = ("radial", "angular")


def _signature(batch):
    return (
        batch["types"].numel(),
        batch["compute_forces"],
        batch["compute_virial"],
        torch.get_float32_matmul_precision(),
    )


def _static_inputs(batch):
    """Reserve a disconnected atom in a separate structure for unused edges."""
    types = batch["types"]
    n = types.numel()
    inputs = {
        "types": types.new_zeros(n + 1),
        "positions": batch["positions"].new_zeros((n + 1, 3)),
        "structure_ids": types.new_zeros(n + 1),
        "n_atoms_per_structure": types.new_tensor([n, 1]),
        "compute_forces": batch["compute_forces"],
        "compute_virial": batch["compute_virial"],
    }
    inputs["structure_ids"][-1] = 1
    for kind in _KINDS:
        edges = batch[f"{kind}_edges"]
        size = edges.shape[1]
        # Leave space for small changes in coordination along a trajectory.
        capacity = size + max(8, size // 8)
        inputs[f"{kind}_edges"] = edges.new_empty(2, capacity)
        inputs[f"{kind}_offsets"] = batch[f"{kind}_offsets"].new_empty(capacity, 3)
    return inputs


def _update(inputs, batch, params):
    n = batch["types"].numel()
    inputs["types"][:n].copy_(batch["types"])
    inputs["positions"][:n].copy_(batch["positions"])
    for kind in _KINDS:
        edges = inputs[f"{kind}_edges"]
        shifts = inputs[f"{kind}_offsets"]
        length = batch[f"{kind}_edges"].shape[1]
        edges[:, :length].copy_(batch[f"{kind}_edges"])
        shifts[:length].copy_(batch[f"{kind}_offsets"])
        # Also overwrite slots which were real in the previous frame. A
        # nonzero self-image avoids singular directions in the dummy structure.
        edges[:, length:].fill_(n)
        shifts[length:].zero_()
        shifts[length:, 0].fill_(params[f"rcut_{kind}"])


class _FrameGraph:
    def __init__(self, model, batch):
        self.signature = _signature(batch)
        self.inputs = _static_inputs(batch)
        _update(self.inputs, batch, model.params)
        current = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(2):
                model(self.inputs)
        current.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = model(self.inputs)

    def fits(self, batch):
        return self.signature == _signature(batch) and all(
            batch[f"{kind}_edges"].shape[1] <= self.inputs[f"{kind}_edges"].shape[1]
            for kind in _KINDS
        )


class InferenceGraphs:
    """Capture up to two shapes or property combinations, then fall back."""

    def __init__(self, model):
        self.model = model
        self.clear()

    def clear(self):
        self.frames = []
        self.hits = 0
        self.fallbacks = 0

    def __call__(self, batch):
        if (
            torch.is_autocast_enabled()
            or torch.are_deterministic_algorithms_enabled()
            or any(not batch[f"{kind}_edges"].numel() for kind in _KINDS)
        ):
            self.fallbacks += 1
            return self.model(batch)
        with torch.cuda.device(batch["types"].device):
            for frame in self.frames:
                if frame.fits(batch):
                    _update(frame.inputs, batch, self.model.params)
                    self.hits += 1
                    break
            else:
                if len(self.frames) >= 2:
                    self.fallbacks += 1
                    return self.model(batch)
                frame = _FrameGraph(self.model, batch)
                self.frames.append(frame)
            frame.graph.replay()
            return frame.output
