"""Scalar and angular-state message passing for Mobius."""

from __future__ import annotations

import torch
import torch.nn as nn

from .descriptor import chebyshev_basis
from .fusion import MAX_FUSED_ORDER
from .layers import RMSNorm, activation_factory


class _ScalarMessageBlock(nn.Module):
    """Shared edge embedding, grouped scalar messages and invariant readout."""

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
        norm_eps: float,
        support_limit: float | None = None,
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
        self.fuse_scalar = False
        self.fuse_angular = False
        self.fuse_probes = self.fuse_basis = self.fuse_silu = False
        self.angular_channels = int(angular_channels)
        self.basis_size = int(basis_size)
        self.cutoff = float(cutoff)
        self.support_limit = support_limit
        self.n_elements = int(n_elements)

        self.input_norm = RMSNorm(hidden_dim, eps=norm_eps)
        self.pair_embedding = nn.Embedding(n_elements * n_elements, pair_dim)
        edge_input_dim = self.basis_size + pair_dim
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_input_dim, message_dim),
            activation_factory(activation)(),
        )
        self.group_gate = nn.Linear(message_dim, self.message_groups)
        self.value_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def _init_scalar_update(self, invariant_width: int, activation: str, norm_eps: float) -> None:
        message_dim = self.group_gate.in_features
        self.message_norm = RMSNorm(self.hidden_dim, eps=norm_eps)
        self.update = nn.Sequential(
            nn.Linear(self.hidden_dim + invariant_width, message_dim),
            activation_factory(activation)(),
            nn.Linear(message_dim, self.hidden_dim),
        )

    def _edge_features(
        self,
        types: torch.Tensor,
        center: torch.Tensor,
        neighbor: torch.Tensor,
        distances: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.fuse_basis and self._can_fuse(distances):
            from ._triton_basis import message_basis

            radial_basis = message_basis(distances, self.cutoff, self.basis_size)
            cutoff = radial_basis[:, 0]
        else:
            radial_basis = chebyshev_basis(distances, self.cutoff, self.basis_size)
            cutoff = torch.where(
                distances < self.cutoff,
                0.5 * torch.cos(torch.pi * distances / self.cutoff) + 0.5,
                torch.zeros_like(distances),
            )
        pair_index = types[center] * self.n_elements + types[neighbor]
        pair_features = self.pair_embedding(pair_index)
        features = torch.cat((radial_basis, pair_features), dim=-1)
        if self.training and self.fuse_silu and self._can_fuse(features):
            from ._triton_silu import edge_silu

            edge_hidden = edge_silu(self.edge_mlp[0](features))
        else:
            edge_hidden = self.edge_mlp(features)
        return edge_hidden, cutoff

    def _scalar_message(
        self,
        normalized: torch.Tensor,
        center: torch.Tensor,
        neighbor: torch.Tensor,
        gates: torch.Tensor,
    ) -> torch.Tensor:
        values = self.value_projection(normalized)
        if (
            self.fuse_scalar and self._can_fuse(values) and gates.dtype == values.dtype
            and max(values.numel(), gates.numel()) < 2**31
        ):
            from ._triton_scalar import scalar_message

            return scalar_message(values, gates, center, neighbor)
        values = values.index_select(0, neighbor)
        grouped_values = values.reshape(-1, self.message_groups, self.group_width)
        edge_values = (grouped_values * gates.unsqueeze(-1)).reshape(-1, self.hidden_dim)
        scalar_message = normalized.new_zeros(normalized.shape)
        return scalar_message.index_add_(0, center, edge_values)

    @staticmethod
    def _can_fuse(x):
        return (
            x.is_cuda
            and x.dtype in (torch.float32, torch.float64)
            and not torch.is_autocast_enabled()
            and not torch.are_deterministic_algorithms_enabled()
        )

    def _empty_scalar_message(self, hidden: torch.Tensor) -> torch.Tensor:
        # Keep the full block in the training graph on ranks with no edges.
        dependency = sum(parameter.reshape(-1)[0] * 0.0 for parameter in self.parameters())
        return torch.zeros_like(hidden) + dependency

    def _update_hidden(
        self,
        hidden: torch.Tensor,
        scalar_message: torch.Tensor,
        invariants: torch.Tensor,
        center: torch.Tensor,
        cutoff: torch.Tensor | None,
    ) -> torch.Tensor:
        message = self.message_norm(scalar_message)
        if self.support_limit is not None and cutoff is not None:
            # RMSNorm can cancel the decay of an isolated edge. Restore it
            # after normalization, keeping the support in the force graph.
            support = cutoff.new_zeros(hidden.shape[0])
            support.index_add_(0, center, cutoff.square())
            t = (support / self.support_limit).clamp_max(1.0)
            # 1 - (1 - t)^3, stable for small t and C2 at saturation.
            envelope = t * (3.0 + t * (t - 3.0))
            message = message * envelope[:, None]
        update_input = torch.cat((message, invariants), dim=-1)
        return hidden + self.update(update_input)


class MessageBlock(_ScalarMessageBlock):
    """Group scalar messages and contract a transient Cartesian vector within the block."""

    def __init__(self, *, activation: str, norm_eps: float = 1.0e-8, **message_params):
        super().__init__(activation=activation, norm_eps=norm_eps, **message_params)
        channels = self.angular_channels
        if channels:
            self.vector_gate = nn.Linear(self.group_gate.in_features, channels)
            self.vector_source = nn.Linear(self.hidden_dim, channels, bias=False)
            self.vector_mix = nn.Linear(channels, channels, bias=False)
        else:
            self.vector_gate = None
            self.vector_source = None
            self.vector_mix = None
        self._init_scalar_update(channels, activation, norm_eps)

    def _gates(self, edge_hidden, cutoff):
        envelope = cutoff.unsqueeze(-1)
        if self.training and self.fuse_angular and self._can_fuse(edge_hidden):
            # The two projections share the same large per-edge input. Join
            # the small weight matrices so their backward also shares a GEMM.
            weight = torch.cat((self.group_gate.weight, self.vector_gate.weight))
            bias = torch.cat((self.group_gate.bias, self.vector_gate.bias))
            logits = torch.nn.functional.linear(edge_hidden, weight, bias)
            return (logits.sigmoid() * envelope).split(
                (self.message_groups, self.angular_channels), dim=-1
            )
        scalar = self.group_gate(edge_hidden).sigmoid() * envelope
        vector = None
        if self.vector_gate is not None:
            vector = self.vector_gate(edge_hidden).sigmoid() * envelope
        return scalar, vector

    def forward(
        self,
        hidden: torch.Tensor,
        types: torch.Tensor,
        center: torch.Tensor,
        neighbor: torch.Tensor,
        vectors: torch.Tensor,
    ) -> torch.Tensor:
        n_atoms = hidden.shape[0]
        if center.numel() == 0:
            scalar = self._empty_scalar_message(hidden)
            invariants = hidden.new_zeros((n_atoms, self.angular_channels))
            return self._update_hidden(hidden, scalar, invariants, center, None)

        normalized = self.input_norm(hidden)
        distances = torch.linalg.norm(vectors, dim=-1)
        unit_vectors = vectors / distances.clamp_min(1.0e-12).unsqueeze(-1)
        edge_hidden, cutoff = self._edge_features(types, center, neighbor, distances)
        scalar_gates, vector_gates = self._gates(edge_hidden, cutoff)
        scalar = self._scalar_message(normalized, center, neighbor, scalar_gates)
        if self.angular_channels:
            source = self.vector_source(normalized)
            if (
                self.fuse_angular
                and center.numel() < 2**31
                and self._can_fuse(source)
                and source.dtype == vector_gates.dtype == unit_vectors.dtype
            ):
                from ._triton_vector import vector_message

                aggregate = vector_message(source, vector_gates, unit_vectors, center, neighbor)
            else:
                values = vector_gates * source.index_select(0, neighbor)
                edge_vectors = values.unsqueeze(-1) * unit_vectors.unsqueeze(1)
                vector_sum = hidden.new_zeros((n_atoms, self.angular_channels, 3))
                vector_sum.index_add_(0, center, edge_vectors)
                aggregate = vector_sum.transpose(1, 2)
            mixed = self.vector_mix(aggregate).transpose(1, 2)
            invariants = mixed.square().sum(dim=-1)
        else:
            invariants = hidden.new_empty((n_atoms, 0))
        return self._update_hidden(hidden, scalar, invariants, center, cutoff)


class AngularStateMessageBlock(_ScalarMessageBlock):
    """Transport each angular state and inject the same-order edge harmonic.

    All components of a given order share a scalar gate for each channel.
    The updated squared norms feed the scalar update in ascending order.
    """

    def __init__(self, *, l_max: int, activation: str, norm_eps: float = 1.0e-8, **message_params):
        super().__init__(activation=activation, norm_eps=norm_eps, **message_params)
        if self.angular_channels <= 0 or l_max <= 0:
            raise ValueError("Angular-state messages require positive angular_channels and l_max.")
        self.l_max = int(l_max)
        channels = self.angular_channels
        angular_width = self.l_max * channels
        self.direction_gates = nn.Linear(
            self.group_gate.in_features + 2 * angular_width, 2 * angular_width
        )
        self.direction_mix = nn.ModuleList(
            nn.Linear(channels, channels, bias=False) for _ in range(self.l_max)
        )
        self._init_scalar_update(angular_width, activation, norm_eps)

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
        widths = [2 * order + 1 for order in range(1, self.l_max + 1)]
        states = direction.split(widths, dim=-1)
        if center.numel():
            distances = torch.linalg.norm(vectors, dim=-1)
            edge_hidden, cutoff = self._edge_features(types, center, neighbor, distances)
            gates = self.group_gate(edge_hidden).sigmoid() * cutoff.unsqueeze(-1)
            scalar = self._scalar_message(self.input_norm(hidden), center, neighbor, gates)
            # Pack each order once per atom before gathering entire rows per edge.
            states = [state.contiguous() for state in states]
            bases = harmonics.split(widths, dim=-1)
            compatible = (
                (self.fuse_probes or self.fuse_angular)
                and center.numel() < 2**31
                and self._can_fuse(direction)
                and harmonics.dtype == direction.dtype == cutoff.dtype
            )
            use_probes = compatible and self.fuse_probes
            use_transport = compatible and self.fuse_angular
            if use_probes:
                from ._triton_probes import probes
            if use_transport:
                from ._triton_transport import transport as aggregate

            center_probes, neighbor_probes = [], []
            for order, (state, basis) in enumerate(zip(states, bases), start=1):
                if use_probes and order <= MAX_FUSED_ORDER:
                    pc, pn = probes(state, basis, center, neighbor)
                else:
                    pc = (state.index_select(0, center) * basis.unsqueeze(1)).sum(-1)
                    pn = (state.index_select(0, neighbor) * basis.unsqueeze(1)).sum(-1)
                center_probes.append(pc)
                neighbor_probes.append(((-1) ** order) * pn)
            gate_input = torch.cat([edge_hidden, *center_probes, *neighbor_probes], dim=-1)
            gates = self.direction_gates(gate_input).tanh()
            if use_transport:
                # Apply the shared cutoff before expanding the component axis.
                gates = gates * cutoff.unsqueeze(-1)
            parts = gates.split(self.angular_channels, dim=-1)
            transport, injection = parts[: self.l_max], parts[self.l_max :]

            updated = []
            direction_cutoff = cutoff.view(-1, 1, 1)
            for index, (state, basis, mix) in enumerate(zip(states, bases, self.direction_mix)):
                mixed = mix(state.transpose(1, 2)).transpose(1, 2).contiguous()
                if use_transport and index < MAX_FUSED_ORDER:
                    delta = aggregate(
                        mixed, basis, transport[index], injection[index], center, neighbor
                    )
                    updated.append(state + delta)
                    continue
                message = (
                    transport[index].unsqueeze(-1) * mixed.index_select(0, neighbor)
                    + injection[index].unsqueeze(-1) * basis.unsqueeze(1)
                )
                # The shared gate tensor already includes the cutoff if lower
                # orders used transport. Apply it exactly once at higher orders.
                if not use_transport:
                    message = direction_cutoff * message
                updated.append(state.index_add(0, center, message))
        else:
            scalar = self._empty_scalar_message(hidden)
            cutoff = None
            updated = states

        norms = torch.cat([state.square().sum(dim=-1) for state in updated], dim=-1)
        return self._update_hidden(hidden, scalar, norms, center, cutoff), torch.cat(updated, dim=-1)
