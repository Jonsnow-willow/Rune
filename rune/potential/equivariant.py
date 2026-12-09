"""Angular state encoding and local invariant feedback."""

from __future__ import annotations

import torch
import torch.nn as nn

from .layers import activation_factory


class DirectionEncoder(nn.Module):
    """Project normalized angular moments along the radial channel axis.

    Input moments have shape ``[atoms, n_desc, l_max * (l_max + 2)]``.
    Each order ``l=1,...,l_max`` has its own channel map, shared by all
    ``2*l+1`` angular components. The input basis must have a Euclidean
    invariant metric; raw NEP-style polynomial components do not.
    """

    def __init__(self, n_desc: int, channels: int, l_max: int):
        super().__init__()
        if n_desc <= 0 or channels <= 0 or l_max <= 0:
            raise ValueError("DirectionEncoder dimensions must be positive.")
        self.n_desc = int(n_desc)
        self.channels = int(channels)
        self.l_max = int(l_max)
        self.projections = nn.ModuleList(
            nn.Linear(self.n_desc, self.channels, bias=False)
            for _ in range(self.l_max)
        )

    def forward(self, normalized_moments: torch.Tensor) -> torch.Tensor:
        states = []
        for order, projection in enumerate(self.projections, start=1):
            start, stop = order * order - 1, (order + 1) ** 2 - 1
            moments = normalized_moments[..., start:stop]
            states.append(projection(moments.transpose(1, 2)).transpose(1, 2))
        return torch.cat(states, dim=-1)


class LocalEquivariantUpdate(nn.Module):
    """Fold the atom's own angular state into its scalar representation."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        message_dim: int,
        angular_channels: int,
        l_max: int,
        activation: str,
    ):
        super().__init__()
        self.l_max = l_max
        self.update = nn.Sequential(
            nn.Linear(l_max * angular_channels, message_dim),
            activation_factory(activation)(),
            nn.Linear(message_dim, hidden_dim),
        )

    def forward(self, hidden: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        norms = []
        for order in range(1, self.l_max + 1):
            start, stop = order * order - 1, (order + 1) ** 2 - 1
            norms.append(direction[..., start:stop].square().sum(dim=-1))
        return hidden + self.update(torch.cat(norms, dim=-1))
