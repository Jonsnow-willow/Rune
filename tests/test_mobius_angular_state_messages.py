"""Shared-weight submodels and geometry checks for angular-state message passing."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from rune.potential.message import MessageBlock
from rune.potential.model import Mobius
from rune.potential.plugin import PLUGIN_NAME, load_model, resolve_params
from rune.runtime.checkpoint import Checkpoint, read_checkpoint
from test_mobius_equivariant import (
    _assert_same_prediction,
    _batch,
    _device,
    _geometry_reference,
    _transform,
    _without_angular_neighbors,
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


def _angular_message_model(device):
    torch.manual_seed(20261209)
    model = _model(dict(state_l_max=_ORDER, angular_channels=_CHANNELS,
                        message_layers=_LAYERS), device)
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

    def test_restrict_matches_independent_models_with_one_shared_state_dict(self):
        device = _device()
        full_model = _angular_message_model(device).eval()
        weights = full_model.state_dict()
        cases = (
            ("local-invariant", False, False, 0, 0),
            ("local-angular", True, False, _ORDER, 0),
            ("scalar-state-messages", False, True, 0, _LAYERS),
        )
        batches = (_batch(device), _without_angular_neighbors(_batch(device)),
                   _batch(device, empty=True))
        for name, angular, messages, order, layers in cases:
            with self.subTest(model=name):
                reference = _model(dict(state_l_max=order, angular_channels=_CHANNELS,
                                        message_layers=layers), device).eval()
                shared = {key: weights[key] for key in reference.state_dict()}
                reference.load_state_dict(shared, strict=True)
                restricted = full_model.extract_submodel(angular_state=angular, messages=messages)
                self.assertFalse(restricted.training)
                self.assertEqual(restricted.state_dict().keys(), shared.keys())
                for key, tensor in restricted.state_dict().items():
                    torch.testing.assert_close(tensor, shared[key], rtol=0, atol=0, msg=key)
                with torch.no_grad():
                    for batch in batches:
                        actual, expected = restricted(batch), reference(batch)
                        for key in ("energy", "energies", "forces", "virial"):
                            _assert_same_prediction(actual[key], expected[key])
                    restricted.q_scaler.zero_()
                    self.assertTrue((full_model.q_scaler > 0).all())

    def test_full_model_matches_geometry_autograd_and_respects_reflections(self):
        device = _device()
        model = _angular_message_model(device).eval()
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

    def test_full_block_with_no_angular_history_reproduces_base_message_update(self):
        device = _device()
        model = _angular_message_model(device).eval()
        batch = _batch(device)
        state = model.descriptor.compute_state(batch)
        edge = state.radial
        basis = model.descriptor.angular.normalized_basis(edge.vectors, _ORDER)
        hidden = model.input_projection(state.values * model.q_scaler)
        hidden = hidden + model.element_embedding(batch["types"])
        history = hidden.new_zeros(hidden.shape[0], _CHANNELS, basis.shape[-1])
        with torch.no_grad():
            for block in model.message_blocks:
                # Disable the higher-order injections for this single-block comparison.
                block.direction_gates.weight.zero_()
                block.direction_gates.bias.zero_()
                args = (batch["types"], edge.center, edge.neighbor, edge.vectors)
                expected = MessageBlock.forward(block, hidden, *args)
                actual, direction = block(hidden, history, *args, basis)
                torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
                self.assertGreater(direction[..., :3].abs().max().item(), 0)
                self.assertEqual(direction[..., 3:].count_nonzero().item(), 0)
                hidden = actual

    def test_full_energy_uses_local_transient_and_persistent_parameters(self):
        device = _device()
        model = _angular_message_model(device).train()
        batch = {**_batch(device), "compute_forces": False, "compute_virial": False}
        model(batch)["energy"].sum().backward()
        weights = [model.direction_encoder.projections[0].weight,
                   model.local_equivariant_update.update[0].weight]
        for block in model.message_blocks:
            weights.extend([block.vector_source.weight, block.vector_mix.weight,
                            block.direction_gates.weight, block.direction_mix[0].weight,
                            block.higher_order_update.weight])
        for parameter in weights:
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(parameter.grad.abs().max().item(), 0)

    def test_empty_edges_keep_all_full_model_parameters_in_training_graph(self):
        device = _device()
        model = _angular_message_model(device).train()
        actual = model(_batch(device, empty=True))
        sum(actual[key].square().sum() for key in ("energy", "forces", "virial")).backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        for key in ("forces", "virial"):
            self.assertEqual(actual[key].count_nonzero().item(), 0)

    def test_two_axis_checkpoints_remain_canonical_after_load_and_resave(self):
        device = _device()
        full = _angular_message_model(device).eval()
        batch = _batch(device)
        cases = (
            (full, _ORDER, _LAYERS),
            (full.extract_submodel(angular_state=False), 0, _LAYERS),
            (full.extract_submodel(messages=False), _ORDER, 0),
            (full.extract_submodel(angular_state=False, messages=False), 0, 0),
        )
        with TemporaryDirectory() as directory:
            for original, order, layers in cases:
                with self.subTest(state_l_max=order, message_layers=layers), torch.no_grad():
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
                        actual = model(batch)
                        for key in ("energy", "energies", "forces", "virial"):
                            _assert_same_prediction(actual[key], expected[key])
