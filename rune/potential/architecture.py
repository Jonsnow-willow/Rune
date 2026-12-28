"""Validate the interaction settings of a resolved Möbius model."""

import math
from collections.abc import Mapping


DESCRIPTOR_DEFAULTS = {
    "rcut_radial": 8.0,
    "rcut_angular": 4.0,
    "n_max_radial": 4,
    "n_max_angular": 4,
    "basis_size_radial": 8,
    "basis_size_angular": 8,
    "l_max": 4,
    "l_max_4body": 2,
    "l_max_5body": 0,
    "has_q_112": 0,
    "has_q_123": 0,
    "has_q_233": 0,
    "has_q_134": 0,
    "max_neighbors_radial": 100,
    "max_neighbors_angular": 30,
    "zbl": None,
}


NETWORK_DEFAULTS = {
    "hidden_dim": 96,
    "blocks": 3,
    "ffn_dim": 192,
    "activation": "silu",
    "message_layers": 2,
    "message_dim": 64,
    "pair_dim": 16,
    "message_groups": 8,
    "message_basis_size": None,
    "message_cutoff": None,
    "smooth_message_cutoff": False,
    "message_support_limit": 1.0,
    "state_l_max": 0,
    "angular_channels": 8,
    "norm_eps": 1.0e-8,
}


# Recipe maxima become descriptor dimensions in resolved model parameters.
DESCRIPTOR_SIZES = {
    "n_max_radial": "n_desc_radial",
    "n_max_angular": "n_desc_angular",
    "basis_size_radial": "k_max_radial",
    "basis_size_angular": "k_max_angular",
}
_RESOLVED_FIELDS = (
    (DESCRIPTOR_DEFAULTS.keys() - DESCRIPTOR_SIZES.keys())
    | set(DESCRIPTOR_SIZES.values())
    | NETWORK_DEFAULTS.keys()
    | {"elements", "n_types", "has_q_222", "has_q_1111", "descriptor_scaler", "model"}
)


def validate_interaction_params(params: Mapping) -> None:
    """Require a resolved angular order, message depth and angular channel width."""
    if not isinstance(params, Mapping):
        raise TypeError("Model params must be a mapping.")
    unknown = sorted(params.keys() - _RESOLVED_FIELDS)
    if unknown:
        raise ValueError(f"Unknown resolved model parameter(s): {', '.join(unknown)}")
    missing = {"state_l_max", "message_layers", "angular_channels"}.difference(params)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"Missing resolved architecture fields: {names}.")

    descriptor_order = params["l_max"]
    if type(descriptor_order) is not int or not 0 <= descriptor_order <= 8:
        raise ValueError("l_max must be an integer in 0..8.")
    order = params["state_l_max"]
    if type(order) is not int or not 0 <= order <= descriptor_order:
        raise ValueError("state_l_max must be an integer in 0..l_max.")
    layers = params["message_layers"]
    if type(layers) is not int or layers < 0:
        raise ValueError("message_layers must be a nonnegative integer.")
    smooth = params.get("smooth_message_cutoff", False)
    if type(smooth) is not bool:
        raise ValueError("smooth_message_cutoff must be a boolean.")
    if smooth and not layers:
        raise ValueError("smooth_message_cutoff requires positive message_layers.")
    default_limit = NETWORK_DEFAULTS["message_support_limit"]
    limit = params.get("message_support_limit", default_limit)
    if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
        raise ValueError("message_support_limit must be finite and positive.")
    if not smooth and limit != default_limit:
        raise ValueError("A custom message_support_limit requires smooth_message_cutoff.")
    channels = params["angular_channels"]
    if type(channels) is not int or channels < 0 or (order > 0 and channels == 0):
        raise ValueError("angular_channels must be nonnegative and positive for angular states.")
