"""Shape policy shared by the Möbius trainer and calculator. No Triton import."""

from __future__ import annotations

from torch import nn

from .layers import RMSNorm


# Scalar and Cartesian kernels own a full reduction row in one program.
# Angular kernels iterate over bounded tiles instead, even for very wide states.
SCALAR_TILE = 256
VECTOR_TILE = 128
MAX_FUSED_ORDER = 4
RMS_WIDTHS = (64, 128, 256)


def supports_basis(size):
    return 1 < size <= 32


def configure_messages(model, enabled):
    """Select independent paths without changing the module or checkpoint layout."""
    enabled = bool(enabled and model.message_layers)
    active = False
    for block in model.message_blocks:
        block.fuse_scalar = enabled and block.group_width <= SCALAR_TILE
        block.fuse_angular = enabled and (
            model.uses_angular_state or 0 < block.angular_channels <= VECTOR_TILE
        )
        block.fuse_probes = block.fuse_angular and model.uses_angular_state
        block.fuse_basis = enabled and supports_basis(block.basis_size)
        block.fuse_silu = enabled and isinstance(block.edge_mlp[1], nn.SiLU)
        active |= block.fuse_scalar or block.fuse_angular or block.fuse_basis
        active |= model.training and block.fuse_silu

    for layer in model.modules():
        if isinstance(layer, RMSNorm):
            layer.fused = enabled and not model.uses_angular_state and layer.dimension in RMS_WIDTHS
            active |= model.training and layer.fused
    model.descriptor.angular.compact_messages = active
    return active


def kernel_report(model):
    """Describe the selected plan. Empty inputs and autocast can bypass launches."""
    descriptor = model.descriptor
    angular = descriptor.angular
    order = model.state_l_max
    block = model.message_blocks[0] if model.message_layers else None

    def path(active, reason="disabled or unavailable"):
        return "triton" if active else f"pytorch ({reason})"

    def basis(size, active):
        return path(active and supports_basis(size), "basis count outside 2..32"
                    if not supports_basis(size) else "disabled or unavailable")

    invariant_shape = (angular.L_max == 4 and angular.has_q_222
                       and angular.has_q_1111 and angular.has_q_112)
    plan = dict(
        radial_basis=basis(descriptor.radial.k_max, angular.fused),
        angular_basis=basis(angular.k_max, angular.fused),
        descriptor_harmonics=path(angular.fused) if angular.L_max == 4 else "pytorch (l_max != 4)",
        core_invariants=path(angular.fused) if invariant_shape else "pytorch (invariant set)",
        rms_norm=path(any(isinstance(m, RMSNorm) and m.fused for m in model.modules()))
        if model.training and block and not order and model.hidden_dim in RMS_WIDTHS
        else "pytorch (training policy or width)",
    )
    if not block:
        return plan
    # All message layers share a resolved architecture and the same policy.
    plan.update(
        angular_channels=block.angular_channels, group_width=block.group_width,
        message_basis=basis(block.basis_size, block.fuse_basis),
        scalar=path(block.fuse_scalar) if block.group_width <= SCALAR_TILE
        else "pytorch (group exceeds row tile)",
    )
    if model.training:
        plan["edge_silu_double_backward"] = (path(block.fuse_silu)
            if isinstance(block.edge_mlp[1], nn.SiLU) else "not applicable")
    if order:
        plan["message_harmonics"] = path(angular.fused) if order == 4 else "pytorch (state_l_max != 4)"
        for name, selected in (("probes", block.fuse_probes), ("transport", block.fuse_angular)):
            plan[name] = [path(selected) if l <= MAX_FUSED_ORDER else "pytorch (higher order)"
                          for l in range(1, order + 1)]
    elif block.angular_channels:
        plan["vector"] = (path(block.fuse_angular) if block.angular_channels <= VECTOR_TILE
                          else "pytorch (channels exceed row tile)")
    return plan
