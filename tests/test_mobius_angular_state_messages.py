"""Kernel, geometry and checkpoint checks for angular-state message passing."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from rune.potential.model import Mobius
from rune.potential.plugin import PLUGIN_NAME, load_model, resolve_params
from rune.runtime.checkpoint import Checkpoint, read_checkpoint
from test_mobius_equivariant import (
    _assert_same_prediction,
    _batch,
    _device,
    _geometry_reference,
    _transform,
)


_COMMON = dict(
    elements=["Fe", "C"], hidden_dim=8, blocks=1, ffn_dim=12,
    message_dim=8, message_groups=2, pair_dim=3, message_basis_size=3,
    l_max=4, l_max_4body=2, n_max_radial=1, n_max_angular=1,
    basis_size_radial=2, basis_size_angular=2, rcut_radial=4.8, rcut_angular=4.4,
)
_ORDER = 2
_CHANNELS = 3
_LAYERS = 2


def _model(config, device):
    return Mobius(resolve_params({**_COMMON, **config})).to(
        device=device, dtype=torch.float64
    )


def _scaled_model(device, *, order=_ORDER, layers=_LAYERS):
    torch.manual_seed(20261209)
    model = _model(dict(state_l_max=order, angular_channels=_CHANNELS,
                        message_layers=layers), device)
    with torch.no_grad():
        model.q_scaler.copy_(torch.linspace(
            0.5, 2.0, model.q_scaler.numel(), dtype=model.q_scaler.dtype,
            device=device,
        ).reshape_as(model.q_scaler))
    return model


class AngularStateMessageTests(unittest.TestCase):
    def test_retired_architecture_fields_are_rejected_at_configuration_and_load(self):
        axes = dict(state_l_max=_ORDER, angular_channels=_CHANNELS, message_layers=_LAYERS)
        for name, value in (("message_mode", "equivariant"), ("vector_channels", _CHANNELS),
                            ("equivariant_channels", _CHANNELS), ("equivariant_l_max", _ORDER),
                            ("eq_kernel_version", 1)):
            with self.subTest(field=name), self.assertRaisesRegex(ValueError, name):
                resolve_params({**_COMMON, **axes, name: value})
        model = _model(axes, _device())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "unsupported.pt"
            torch.save(dict(plugin={"name": PLUGIN_NAME}, model_state_dict=model.state_dict(),
                            model_params={**model.params, "eq_kernel_version": 1}), path)
            with self.assertRaisesRegex(ValueError, "eq_kernel_version"):
                load_model(path, device="cpu")

    def test_legacy_angular_message_weights_cannot_load_as_new_messages(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-angular-state.pt"
            for order in (1, 4):
                with self.subTest(order=order):
                    model = _model(dict(state_l_max=order, angular_channels=_CHANNELS,
                                        message_layers=1), "cpu")
                    weights = model.state_dict()
                    prefix = "message_blocks.0."
                    # The legacy kernel reused the scalar-state block's vector branch and scalar update.
                    scalar_model = _model(dict(state_l_max=0, angular_channels=_CHANNELS,
                                               message_layers=1), "cpu")
                    weights.update({prefix + key: value
                                    for key, value in scalar_model.message_blocks[0].state_dict().items()})
                    gate = prefix + "direction_gates."
                    for suffix in ("weight", "bias"):
                        weights[gate + suffix] = weights[gate + suffix][:_CHANNELS * (2 * order - 1)]
                    if order > 1:
                        weights[prefix + "higher_order_update.weight"] = weights[gate + "weight"].new_zeros(
                            (model.message_dim, (order - 1) * _CHANNELS)
                        )
                    torch.save(dict(plugin={"name": PLUGIN_NAME}, model_params=model.params,
                                    model_state_dict=weights), path)
                    with self.assertRaisesRegex(RuntimeError, r"size mismatch for message_blocks\.0\.direction_gates"):
                        load_model(path, device="cpu")

    def test_full_model_matches_geometry_autograd_and_respects_reflections(self):
        device = _device()
        model = _scaled_model(device).eval()
        batch = _batch(device)
        actual = model(batch)
        expected = _geometry_reference(model, batch)
        for key in ("energy", "forces", "virial"):
            torch.testing.assert_close(actual[key], expected[key], rtol=2e-7, atol=2e-8)
        rotation = batch["positions"].new_tensor(
            [[-3, 4, 12], [12, -3, 4], [4, 12, -3]]
        ) / 13
        reflection = -rotation
        reflected = model(_transform(batch, reflection))
        torch.testing.assert_close(reflected["energy"], actual["energy"], rtol=2e-7, atol=2e-8)
        torch.testing.assert_close(reflected["forces"], actual["forces"] @ reflection.T,
                                   rtol=2e-7, atol=2e-8)
        virial = actual["virial"].reshape(3, 3)
        torch.testing.assert_close(reflected["virial"].reshape(3, 3),
                                   reflection @ virial @ reflection.T,
                                   rtol=2e-7, atol=2e-8)

    @torch.no_grad()
    def test_transport_injection_and_scalar_readout_at_every_order(self):
        device = _device()
        for order_limit in (1, 2, 3, 4):
            with self.subTest(state_l_max=order_limit):
                torch.manual_seed(350)
                model = _model(dict(state_l_max=order_limit, angular_channels=_CHANNELS,
                                    message_layers=1), device).eval()
                block = model.message_blocks[0]
                hidden = torch.randn(3, model.hidden_dim, device=device, dtype=torch.float64)
                types = torch.tensor([0, 1, 0], device=device)
                center = torch.tensor([0, 0, 1], device=device)
                neighbor = torch.tensor([1, 2, 2], device=device)
                vectors = hidden.new_tensor([[0.2, 1.1, -0.5], [2.2, -0.6, 0.0], [5.1, 0.0, 0.0]])
                basis = model.descriptor.angular.normalized_basis(vectors, order_limit)
                history = torch.randn(3, _CHANNELS, basis.size(-1), device=device, dtype=hidden.dtype)
                # Fixed, distinct signed coefficients isolate each transport and injection.
                gates = torch.linspace(-0.85, 0.75, 2 * order_limit * _CHANNELS,
                                       device=device, dtype=hidden.dtype).reshape(2, order_limit, _CHANNELS)
                block.direction_gates.weight.zero_()
                block.direction_gates.bias.copy_(gates.atanh().flatten())
                block.value_projection.weight.zero_()
                actual_hidden, actual_state = block(hidden, history, types, center, neighbor, vectors, basis)

                expected = history.clone()
                norms = []
                for index, mix in enumerate(block.direction_mix):
                    order = index + 1
                    components = slice(order**2 - 1, (order + 1)**2 - 1)
                    # Both in-cutoff edges enter atom 0; the third edge is outside the cutoff.
                    for edge, source in enumerate((1, 2)):
                        distance = vectors[edge].norm()
                        cutoff = (1 + torch.cos(torch.pi * distance / block.cutoff)) / 2
                        transported = mix.weight @ history[source, :, components]
                        injected = gates[1, index, :, None] * basis[edge, components]
                        expected[0, :, components] += cutoff * (gates[0, index, :, None] * transported + injected)
                    norms.append(expected[:, :, components].square().sum(-1))
                torch.testing.assert_close(actual_state, expected, rtol=1e-12, atol=1e-12)
                scalar_input = torch.cat([torch.zeros_like(hidden), *norms], dim=-1)
                torch.testing.assert_close(actual_hidden, hidden + block.update(scalar_input),
                                           rtol=1e-12, atol=1e-12)

    def test_full_energy_uses_local_and_persistent_parameters(self):
        device = _device()
        model = _scaled_model(device).train()
        batch = {**_batch(device), "compute_forces": False, "compute_virial": False}
        model(batch)["energy"].sum().backward()
        weights = [model.direction_encoder.projections[0].weight,
                   model.local_equivariant_update.update[0].weight]
        for block in model.message_blocks:
            weights.extend([block.direction_gates.weight, block.update[0].weight])
            weights.extend(mix.weight for mix in block.direction_mix)
        for parameter in weights:
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(parameter.grad.abs().max().item(), 0)

    def test_empty_edges_keep_all_full_model_parameters_in_training_graph(self):
        device = _device()
        model = _scaled_model(device).train()
        actual = model(_batch(device, empty=True))
        sum(actual[key].square().sum() for key in ("energy", "forces", "virial")).backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        for key in ("forces", "virial"):
            self.assertEqual(actual[key].count_nonzero().item(), 0)

    def test_two_axis_checkpoints_remain_canonical_after_load_and_resave(self):
        device = _device()
        batch = _batch(device)
        with TemporaryDirectory() as directory:
            for order, layers in ((0, 0), (0, _LAYERS), (_ORDER, 0), (_ORDER, _LAYERS)):
                with self.subTest(state_l_max=order, message_layers=layers), torch.no_grad():
                    original = _scaled_model(device, order=order, layers=layers).eval()
                    model = original
                    expected = model(batch)
                    for filename in ("first.pt", "resaved.pt"):
                        writer = Checkpoint(directory, {}, {"name": PLUGIN_NAME}, model.params)
                        path = writer.save(filename, model, optimizer=None, epoch=1, best_metric=0.)
                        params = read_checkpoint(path)["model_params"]
                        self.assertEqual((params["state_l_max"], params["message_layers"],
                                          params["angular_channels"]), (order, layers, _CHANNELS))
                        model = load_model(path, device=device).eval()
                        self.assertEqual(model.state_dict().keys(), original.state_dict().keys())
                        torch.testing.assert_close(model.q_scaler, original.q_scaler, rtol=0, atol=0)
                        actual = model(batch)
                        for key in ("energy", "energies", "forces", "virial"):
                            _assert_same_prediction(actual[key], expected[key])
