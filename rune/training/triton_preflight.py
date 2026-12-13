"""Exercise requested Möbius training kernels before DDP or CUDA capture."""

from __future__ import annotations

import torch


def set_fusion(model, *, messages: bool, descriptors: bool) -> dict[str, str]:
    """Apply both switches, including disabling a previously enabled path."""
    failures = {}
    autocast = torch.is_autocast_enabled()
    use_descriptors = model.enable_triton_descriptors(descriptors and not autocast)
    use_messages = model.enable_triton_messages(messages and not autocast)
    if descriptors and not use_descriptors:
        failures["descriptors"] = "Triton unavailable for this device or precision"
    if messages and not use_messages:
        failures["messages"] = "No compatible Triton message kernel for this model or device"
    return failures


@torch.enable_grad()
def _exercise(model, loss):
    # Eight independent dimers give 16 directed edges, including both directions
    # and no padding. This exercises aligned kernels without reading train data.
    scale = model.q_scaler
    cutoff = min(model.params["rcut_radial"], model.params["rcut_angular"])
    if model.message_layers:
        cutoff = min(cutoff, model.params["message_cutoff"])
    positions = scale.new_tensor([[0, 0, 0], [0.42, 0.23, 0.11]]).repeat(8, 1) * cutoff
    i = torch.arange(16, device=scale.device)
    edges = torch.stack((i, i ^ 1))
    batch = {
        "types": i % min(model.n_elements, 2),
        "positions": positions,
        "n_atoms_per_structure": i.new_full((8,), 2),
        "structure_ids": i // 2,
        "radial_edges": edges,
        "angular_edges": edges,
        "radial_offsets": torch.zeros_like(positions),
        "angular_offsets": torch.zeros_like(positions),
        "compute_forces": bool(loss["forces"]),
        "compute_virial": bool(loss["virial"]),
    }
    pred = model(batch)
    # A nonconstant force seed avoids cancellation of opposite force vectors.
    objective = loss["energy"] * pred["energy"].abs().mean()
    for name in ("forces", "virial"):
        if loss[name]:
            objective = objective + loss[name] * pred[name].abs().mean()
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    gradients = torch.autograd.grad(objective, parameters)
    values = (objective, *pred.values(), *gradients)
    if not torch.stack([torch.isfinite(x).all() for x in values]).all().item():
        raise FloatingPointError("Non-finite prediction or gradient in Triton preflight")


def _compiler_errors():
    # Optional dependency. Only try to import it after the device/model checks.
    from triton.compiler import errors

    return tuple(
        getattr(errors, name)
        for name in ("CompilationError", "PTXASError")
        if hasattr(errors, name)
    )


def preflight(model, *, messages: bool, descriptors: bool, loss: dict) -> dict[str, str]:
    """Return reasons for rejected paths. Leave only successful paths enabled.

    This probe covers the model's training kernels, including mixed derivatives
    for force and virial supervision. New shapes can still require JIT work.
    CUDA, numerical and model errors must propagate without retries.
    """
    requested = {"messages": messages, "descriptors": descriptors}
    failures = set_fusion(model, **requested)
    active = [k for k, v in requested.items() if v and k not in failures]
    if not active:
        return failures
    try:
        errors = _compiler_errors()
    except ImportError as exc:
        set_fusion(model, messages=False, descriptors=False)
        return {**failures, **dict.fromkeys(active, f"Triton import failed: {exc}")}

    def probe():
        try:
            _exercise(model, loss)
        except errors as exc:
            return f"{type(exc).__name__}: {exc}"
        return None

    modes = [(layer, layer.training) for layer in model.modules()]
    gpu = model.q_scaler.device
    with torch.random.fork_rng(devices=[gpu] if gpu.type == "cuda" else []):
        try:
            model.train()
            failure = probe()
            if failure is None:
                return failures
            failures.update(dict.fromkeys(active, failure))
            if len(active) == 2:
                # Retry only after a known compiler failure. Keep one verified
                # subset even when the two families fail only in combination.
                for name in ("descriptors", "messages"):
                    set_fusion(
                        model, messages=name == "messages", descriptors=name == "descriptors"
                    )
                    reason = probe()
                    if reason is None:
                        del failures[name]
                        return failures
                    failures[name] = reason
            set_fusion(model, messages=False, descriptors=False)
            return failures
        finally:
            for layer, was_training in modes:
                layer.training = was_training
