"""CUDA-oriented scalar and low-rank vector message passing for Mobius."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .descriptor import C3B_VALUES, chebyshev_basis
from .layers import RMSNorm, activation_factory


class MessageBlock(nn.Module):
    r"""A grouped scalar message plus an immediately contracted ``l=1`` path.

    For directed edge ``i <- j`` the scalar channels are divided into ``G``
    fixed groups and updated with

    ``m_ic = sum_j a_ij,g(c) (W_v h_j)_c``.

    The narrow vector branch constructs

    ``v_ia = sum_j a^v_ija s_ja r_hat_ij``

    and immediately reduces it to invariant scalars ``t_ia = v_ia dot v_ia``.
    No vector state survives the block, so the persistent representation stays
    scalar and fixed-shape.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        message_dim: int,
        pair_dim: int,
        message_groups: int,
        angular_channels: int,
        n_elements: int,
        basis_size: int,
        cutoff: float,
        activation: str,
        norm_eps: float = 1.0e-8,
    ):
        super().__init__()
        if message_groups <= 0:
            raise ValueError("message_groups must be positive.")
        if hidden_dim % message_groups != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by "
                f"message_groups ({message_groups})."
            )
        if angular_channels < 0:
            raise ValueError("angular_channels cannot be negative.")
        if basis_size <= 0:
            raise ValueError("message basis_size must be positive.")
        if cutoff <= 0.0:
            raise ValueError("message cutoff must be positive.")

        self.hidden_dim = int(hidden_dim)
        self.message_groups = int(message_groups)
        self.group_width = self.hidden_dim // self.message_groups
        self.angular_channels = int(angular_channels)
        self.basis_size = int(basis_size)
        self.cutoff = float(cutoff)
        self.n_elements = int(n_elements)

        make_activation = activation_factory(activation)
        self.input_norm = RMSNorm(hidden_dim, eps=norm_eps)
        self.pair_embedding = nn.Embedding(n_elements * n_elements, pair_dim)
        edge_input_dim = self.basis_size + pair_dim
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_input_dim, message_dim),
            make_activation(),
        )
        self.group_gate = nn.Linear(message_dim, self.message_groups)
        self.value_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)

        if self.angular_channels:
            self.vector_gate = nn.Linear(message_dim, self.angular_channels)
            self.vector_source = nn.Linear(
                hidden_dim, self.angular_channels, bias=False
            )
            # A fixed-width channel mixing before contraction increases the
            # rank of directional correlations without a tensor product.
            self.vector_mix = nn.Linear(
                self.angular_channels, self.angular_channels, bias=False
            )
        else:
            self.vector_gate = None
            self.vector_source = None
            self.vector_mix = None

        update_input_dim = hidden_dim + self.angular_channels
        self.message_norm = RMSNorm(hidden_dim, eps=norm_eps)
        self.update = nn.Sequential(
            nn.Linear(update_input_dim, message_dim),
            make_activation(),
            nn.Linear(message_dim, hidden_dim),
        )

    def _edge_features(
        self,
        types: torch.Tensor,
        center: torch.Tensor,
        neighbor: torch.Tensor,
        vectors: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        distances = torch.linalg.norm(vectors, dim=-1)
        safe_distances = torch.clamp(distances, min=1.0e-12)
        unit_vectors = vectors / safe_distances.unsqueeze(-1)
        radial_basis = chebyshev_basis(
            distances, self.cutoff, self.basis_size
        )
        pair_index = types[center] * self.n_elements + types[neighbor]
        pair_features = self.pair_embedding(pair_index)
        edge_hidden = self.edge_mlp(
            torch.cat((radial_basis, pair_features), dim=-1)
        )
        cutoff = torch.where(
            distances < self.cutoff,
            0.5 * torch.cos(torch.pi * distances / self.cutoff) + 0.5,
            torch.zeros_like(distances),
        )
        return edge_hidden, cutoff, unit_vectors

    def _aggregate_messages(
        self,
        hidden: torch.Tensor,
        types: torch.Tensor,
        center: torch.Tensor,
        neighbor: torch.Tensor,
        vectors: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the scalar sum, mixed Cartesian vector, edge embedding and cutoff."""
        n_atoms = hidden.shape[0]
        normalized = self.input_norm(hidden)

        if center.numel() == 0:
            # Keep every parameter in the graph so DDP can use its faster
            # static reduction path even for structures with no edges.
            parameter_dependency = sum(
                parameter.reshape(-1)[0] * 0.0
                for parameter in self.parameters()
            )
            scalar_message = hidden.new_zeros(
                (n_atoms, self.hidden_dim)
            ) + parameter_dependency
            mixed = hidden.new_zeros(
                (n_atoms, self.angular_channels, 3)
            ) + parameter_dependency
            return (
                scalar_message,
                mixed,
                hidden.new_empty((0, self.group_gate.in_features)),
                vectors.new_empty((0,)),
            )

        edge_hidden, cutoff, unit_vectors = self._edge_features(
            types, center, neighbor, vectors
        )
        gates = torch.sigmoid(self.group_gate(edge_hidden))
        gates = gates * cutoff.unsqueeze(-1)

        values = self.value_projection(normalized)[neighbor]
        grouped_values = values.reshape(
            -1, self.message_groups, self.group_width
        )
        edge_values = (grouped_values * gates.unsqueeze(-1)).reshape(
            -1, self.hidden_dim
        )
        scalar_message = hidden.new_zeros((n_atoms, self.hidden_dim))
        scalar_message.scatter_add_(
            0, center.unsqueeze(-1).expand_as(edge_values), edge_values
        )

        if self.angular_channels:
            vector_gates = torch.sigmoid(self.vector_gate(edge_hidden))
            vector_gates = vector_gates * cutoff.unsqueeze(-1)
            source = self.vector_source(normalized)[neighbor]
            edge_vectors = (
                vector_gates * source
            ).unsqueeze(-1) * unit_vectors.unsqueeze(1)
            vector_sum = hidden.new_zeros((n_atoms, self.angular_channels, 3))
            vector_sum.scatter_add_(
                0,
                center.view(-1, 1, 1).expand_as(edge_vectors),
                edge_vectors,
            )
            # Channel mixing commutes with rotations of the Cartesian axes.
            mixed = self.vector_mix(vector_sum.transpose(1, 2)).transpose(1, 2)
        else:
            mixed = hidden.new_empty((n_atoms, 0, 3))
        return scalar_message, mixed, edge_hidden, cutoff

    def _update_hidden(
        self,
        hidden: torch.Tensor,
        scalar_message: torch.Tensor,
        vector_invariants: torch.Tensor,
        extra_preactivation: torch.Tensor | None = None,
    ) -> torch.Tensor:
        update_input = torch.cat(
            (self.message_norm(scalar_message), vector_invariants), dim=-1
        )
        if extra_preactivation is None:
            return hidden + self.update(update_input)
        preactivation = self.update[0](update_input) + extra_preactivation
        return hidden + self.update[2](self.update[1](preactivation))

    def forward(
        self,
        hidden: torch.Tensor,
        types: torch.Tensor,
        center: torch.Tensor,
        neighbor: torch.Tensor,
        vectors: torch.Tensor,
    ) -> torch.Tensor:
        scalar, vector, _, _ = self._aggregate_messages(
            hidden, types, center, neighbor, vectors
        )
        return self._update_hidden(hidden, scalar, vector.square().sum(dim=-1))


class AngularStateMessageBlock(MessageBlock):
    """Extend scalar and Cartesian vector messages with persistent angular state.

    The state and edge harmonics use the descriptor's orthonormal real basis.
    The first three components of that basis are k*(z, x, y), where
    k = sqrt(3/(4*pi)). Higher orders are packed consecutively by angular order.
    """

    def __init__(self, *, l_max: int, **message_params):
        super().__init__(**message_params)
        if self.angular_channels <= 0 or l_max <= 0:
            raise ValueError("Angular-state messages require positive angular_channels and l_max.")
        self.l_max = int(l_max)
        self.l1_scale = math.sqrt(C3B_VALUES[0])
        channels = self.angular_channels
        message_dim = self.group_gate.in_features
        # Each order has a transport gate. The Cartesian vector supplies the l=1 injection.
        self.direction_gates = nn.Linear(
            message_dim + 2 * self.l_max * channels, (2 * self.l_max - 1) * channels
        )
        self.direction_mix = nn.ModuleList(
            nn.Linear(channels, channels, bias=False) for _ in range(self.l_max)
        )
        self.higher_order_update = None
        if self.l_max > 1:
            self.higher_order_update = nn.Linear(
                (self.l_max - 1) * channels, message_dim, bias=False
            )

    def forward(
        self,
        hidden: torch.Tensor,
        direction: torch.Tensor,
        types: torch.Tensor,
        center: torch.Tensor,
        neighbor: torch.Tensor,
        vectors: torch.Tensor,
        harmonics: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scalar, vector, edge_hidden, cutoff = self._aggregate_messages(
            hidden, types, center, neighbor, vectors
        )
        widths = [2 * order + 1 for order in range(1, self.l_max + 1)]
        states = direction.split(widths, dim=-1)
        if center.numel():
            bases = harmonics.split(widths, dim=-1)
            center_probes, neighbor_probes = [], []
            for order, (state, basis) in enumerate(zip(states, bases), start=1):
                center_probes.append((state[center] * basis[:, None]).sum(dim=-1))
                neighbor_probes.append(
                    ((-1) ** order) * (state[neighbor] * basis[:, None]).sum(dim=-1)
                )
            gate_input = torch.cat(
                [edge_hidden, *center_probes, *neighbor_probes], dim=-1
            )
            gates = self.direction_gates(gate_input).tanh().reshape(
                center.numel(), 2 * self.l_max - 1, self.angular_channels
            )

            updated = []
            for index, (state, basis, mix) in enumerate(
                zip(states, bases, self.direction_mix)
            ):
                transported = mix(state.transpose(1, 2)).transpose(1, 2)[neighbor]
                message = gates[:, index, :, None] * transported
                if index:
                    injection_gate = gates[:, self.l_max + index - 1, :, None]
                    message = message + injection_gate * basis[:, None]
                message = cutoff[:, None, None] * message
                updated.append(
                    state.scatter_add(0, center[:, None, None].expand_as(message), message)
                )
            # Convert the Cartesian vector to the l=1 basis after channel mixing.
            updated[0] = updated[0] + self.l1_scale * vector.roll(1, dims=-1)
        else:
            updated = list(states)

        # The shared scalar update expects a squared norm in Cartesian units.
        l1_norm = updated[0].square().sum(dim=-1) / self.l1_scale**2
        extra = None
        if self.higher_order_update is not None:
            higher_norms = torch.cat(
                [state.square().sum(dim=-1) for state in updated[1:]], dim=-1
            )
            extra = self.higher_order_update(higher_norms)
        new_hidden = self._update_hidden(hidden, scalar, l1_norm, extra)
        return new_hidden, torch.cat(updated, dim=-1)
