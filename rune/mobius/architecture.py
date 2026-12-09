"""Normalize Möbius interaction settings from recipes and saved checkpoints."""

from collections.abc import Mapping


def normalize_interaction_params(params: Mapping) -> dict:
    """Return a copy with canonical axes and the historical EQ kernel if needed."""
    if not isinstance(params, Mapping):
        raise TypeError("Model params must be a mapping.")
    result = dict(params)
    uses_axes = "state_l_max" in params or "angular_channels" in params
    mode = result.pop("message_mode", None)
    if "message_mode" in params and mode not in ("scalar", "equivariant", "local_equivariant"):
        raise ValueError(f"Unknown Möbius message_mode: {mode!r}.")
    layers = params.get("message_layers", 2)
    if type(layers) is not int or layers < 0:
        raise ValueError("message_layers must be a nonnegative integer.")
    descriptor_order = params.get("l_max", 4)
    # The recipe resolver checks its 1..8 descriptor range separately.
    # A directly constructed scalar model may have zero angular orders.
    if type(descriptor_order) is not int or not 0 <= descriptor_order <= 8:
        raise ValueError("l_max must be an integer in 0..8.")

    angular_mode = mode in ("equivariant", "local_equivariant")
    old_order = result.pop("equivariant_l_max", None)
    default_order = descriptor_order if angular_mode else 0
    order = params.get("state_l_max", default_order if old_order is None else old_order)
    if type(order) is not int or not 0 <= order <= descriptor_order:
        raise ValueError("state_l_max (legacy equivariant_l_max) must be in 0..l_max.")
    if old_order is not None and (type(old_order) is not int or old_order != order):
        raise ValueError("state_l_max and equivariant_l_max disagree.")
    if angular_mode and order == 0:
        raise ValueError("An angular message_mode requires a positive equivariant_l_max.")
    if mode == "equivariant" and layers == 0:
        raise ValueError("equivariant message_mode requires message_layers >= 1.")
    if mode == "local_equivariant" and layers != 0:
        raise ValueError("local_equivariant message_mode requires message_layers = 0.")
    if mode == "scalar" and order:
        raise ValueError("Scalar message_mode requires state_l_max = 0.")
    if not uses_axes and not angular_mode and (
        "equivariant_channels" in params or "equivariant_l_max" in params
    ):
        raise ValueError("Legacy equivariant parameters require an angular message_mode.")

    # Old EQ and local EQ used equivariant_channels and ignored vector_channels.
    # Old scalar MP used vector_channels. Only the active width belongs in the axes.
    old_vector = result.pop("vector_channels", 8)
    old_angular = result.pop("equivariant_channels", 8)
    if type(old_vector) is not int or old_vector < 0:
        raise ValueError("vector_channels must be a nonnegative integer.")
    if uses_axes:
        widths = [
            params[key] for key in ("angular_channels", "vector_channels", "equivariant_channels")
            if key in params
        ]
        width = widths[0] if widths else 8
        if any(type(value) is not int or value != width for value in widths):
            raise ValueError("angular_channels and its legacy width aliases must agree.")
    else:
        width = old_angular if angular_mode else old_vector
    if type(width) is not int or width < 0 or (order and width == 0):
        raise ValueError("angular_channels (legacy equivariant_channels) must be positive for angular states.")

    legacy_eq = not uses_axes and mode == "equivariant"
    version = result.pop("eq_kernel_version", 1 if legacy_eq else 2)
    if type(version) is not int or version not in (1, 2):
        raise ValueError("eq_kernel_version must be 1 or 2.")
    if "eq_kernel_version" in params and not (order and layers):
        raise ValueError("eq_kernel_version requires angular states and message layers.")
    if version == 1:
        result["eq_kernel_version"] = version
    result.update(state_l_max=order, message_layers=layers, angular_channels=width)
    return result
