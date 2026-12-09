"""Shared-weight reductions and geometry checks for Möbius Europe."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from rune.mobius.message import MessageBlock
from rune.mobius.model import Mobius
from rune.mobius.plugin import PLUGIN_NAME, load_model, resolve_params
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


def _europe(device):
    torch.manual_seed(20261209)
    model = _model(dict(state_l_max=_ORDER, angular_channels=_CHANNELS,
                        message_layers=_LAYERS), device)
    with torch.no_grad():
        model.q_scaler.copy_(torch.linspace(
            0.5, 2.0, model.q_scaler.numel(), dtype=model.q_scaler.dtype,
            device=device,
        ).reshape_as(model.q_scaler))
    return model


class MobiusEuropeTests(unittest.TestCase):
    def test_axes_validate_widths_and_order_and_preserve_legacy_eq(self):
        for overrides in (dict(vector_channels=2), dict(equivariant_channels=2),
                          dict(state_l_max=_COMMON["l_max"] + 1), dict(angular_channels=0)):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                resolve_params({**_COMMON, "state_l_max": 1, "angular_channels": 3, **overrides})
        scalar = _model(dict(state_l_max=0, angular_channels=0), _device())
        self.assertEqual(scalar.params["state_l_max"], 0)
        self.assertIsNone(scalar.message_blocks[0].vector_source)
        legacy = _model(dict(message_mode="equivariant", equivariant_channels=3,
                             vector_channels=2), _device())
        self.assertIn("message_blocks.0.center_context.weight", legacy.state_dict())
        self.assertEqual((legacy.params["state_l_max"], legacy.params["angular_channels"],
                          legacy.params["eq_kernel_version"]), (_COMMON["l_max"], 3, 1))

    def test_existing_equivariant_mode_accepts_axes_without_an_extra_mode_name(self):
        axes = dict(state_l_max=_ORDER, angular_channels=_CHANNELS, message_layers=_LAYERS)
        implicit = resolve_params({**_COMMON, **axes})
        explicit = resolve_params({**_COMMON, **axes, "message_mode": "equivariant"})
        self.assertEqual(implicit, explicit)
        full = Mobius(explicit)
        self.assertNotIn("message_mode", full.params)
        self.assertIn("message_blocks.0.vector_source.weight", full.state_dict())
        self.assertIn("message_blocks.0.direction_gates.weight", full.state_dict())
        for config in ({}, axes):
            with self.subTest(config=config), self.assertRaises(ValueError):
                resolve_params({**_COMMON, **config, "message_mode": "europe"})

    def test_restrict_matches_legacy_models_with_one_shared_state_dict(self):
        device = _device()
        europe = _europe(device).eval()
        weights = europe.state_dict()
        cases = (
            ("Earth", False, False, dict(message_mode="scalar", message_layers=0)),
            ("Mars", True, False, dict(message_mode="local_equivariant", message_layers=0,
                                      equivariant_l_max=_ORDER, equivariant_channels=_CHANNELS)),
            ("Moon", False, True, dict(message_mode="scalar", message_layers=_LAYERS,
                                      vector_channels=_CHANNELS)),
        )
        batches = (_batch(device), _without_angular_neighbors(_batch(device)),
                   _batch(device, empty=True))
        for name, angular, messages, config in cases:
            with self.subTest(model=name):
                reference = _model(config, device).eval()
                shared = {key: weights[key] for key in reference.state_dict()}
                reference.load_state_dict(shared, strict=True)
                restricted = europe.restrict_europe(angular_state=angular, messages=messages)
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
                    self.assertTrue((europe.q_scaler > 0).all())

    def test_full_model_matches_geometry_autograd_and_respects_reflections(self):
        device = _device()
        model = _europe(device).eval()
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

    def test_full_block_with_no_angular_history_reproduces_moon_message(self):
        device = _device()
        model = _europe(device).eval()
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
        model = _europe(device).train()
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
        model = _europe(device).train()
        actual = model(_batch(device, empty=True))
        sum(actual[key].square().sum() for key in ("energy", "forces", "virial")).backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        for key in ("forces", "virial"):
            self.assertEqual(actual[key].count_nonzero().item(), 0)

    def test_two_axis_checkpoints_remain_canonical_after_load_and_resave(self):
        device = _device()
        full = _europe(device).eval()
        batch = _batch(device)
        legacy_fields = {"message_mode", "vector_channels", "equivariant_l_max",
                         "equivariant_channels"}
        cases = (
            (full, _ORDER, _LAYERS),
            (full.restrict_europe(angular_state=False), 0, _LAYERS),
            (full.restrict_europe(messages=False), _ORDER, 0),
            (full.restrict_europe(angular_state=False, messages=False), 0, 0),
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
                        self.assertTrue(legacy_fields.isdisjoint(params))
                        self.assertNotIn("eq_kernel_version", params)
                        self.assertEqual((params["state_l_max"], params["message_layers"],
                                          params["angular_channels"]), (order, layers, _CHANNELS))
                        model = load_model(path, device=device).eval()
                        self.assertEqual(model.state_dict().keys(), original.state_dict().keys())
                        actual = model(batch)
                        for key in ("energy", "energies", "forces", "virial"):
                            _assert_same_prediction(actual[key], expected[key])

    def test_published_checkpoints_keep_baseline_predictions(self):
        # Predictions from e03310e on the fixed periodic Fe/C graph.
        reference = {
            "loc": ((0, 0), (-14.84159660, -26.78743935, 16.39310455)),
            "mp": ((0, 2), (-15.01395416, -29.96584320, 15.88849926)),
            "eq": ((4, 2), (-14.76010227, -26.67206001, 16.33999443)),
        }
        models = Path(__file__).resolve().parents[1] / "models"
        device = _device()
        for name, (axes, values) in reference.items():
            with self.subTest(checkpoint=name), TemporaryDirectory() as directory:
                model = load_model(models / f"mobius-oam-{name}" / "model.pt", device=device)
                writer = Checkpoint(directory, {}, {"name": PLUGIN_NAME}, model.params)
                path = writer.save("resaved.pt", model, optimizer=None, epoch=1, best_metric=0.)
                params = read_checkpoint(path)["model_params"]
                self.assertTrue({"message_mode", "vector_channels", "equivariant_channels",
                                 "equivariant_l_max"}.isdisjoint(params))
                self.assertEqual((params["state_l_max"], params["message_layers"]), axes)
                self.assertEqual(params.get("eq_kernel_version"), 1 if name == "eq" else None)
                model = load_model(path, device=device)
                batch = _batch(device, dtype=torch.float32)
                batch["types"] = torch.tensor(
                    [model.elements.index(s) for s in ("Fe", "C", "Fe", "C")], device=device
                )
                with torch.no_grad():
                    prediction = model.eval()(batch)
                actual = torch.stack((prediction["energy"][0], prediction["forces"][1, 0],
                                      prediction["virial"][0, 4]))
                torch.testing.assert_close(actual, actual.new_tensor(values),
                                           rtol=2e-5, atol=1e-4)
