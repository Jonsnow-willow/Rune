"""Regression tests for the optional post-RMSNorm cutoff in both message paths."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from rune.potential import plugin
from rune.potential.export import export_data
from test_mobius_equivariant import (
    _batch,
    _check_force_loss_parameter_gradients_match_complete_geometry_graph,
    _device,
    _energy,
    _geometry_reference,
    _model,
    _params,
    _transform,
)
from test_mobius_export import _read_export


class SmoothMessageCutoffTests(unittest.TestCase):
    def test_disabled_preserves_checkpoint_and_export_metadata(self):
        original = _params()
        self.assertNotIn("smooth_message_cutoff", original)
        self.assertNotIn("message_support_limit", original)
        self.assertEqual(original, _params(smooth_message_cutoff=False))
        ints, reals, _ = export_data(_model("cpu"))
        self.assertNotIn("smooth_message_cutoff", ints)
        self.assertNotIn("message_support_limit", reals)

    def test_invalid_settings(self):
        for changes in (
            {"smooth_message_cutoff": 1},
            {"smooth_message_cutoff": True, "message_layers": 0},
            {"message_support_limit": 0.5},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                _params(**changes)
        for limit in (True, 0, -1, float("nan"), float("inf")):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, "support_limit"):
                _params(smooth_message_cutoff=True, message_support_limit=limit)

    def test_checkpoint_round_trip_and_native_export(self):
        model = _model("cpu", smooth_message_cutoff=True, message_support_limit=2.0).eval()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "smooth.pt"
            torch.save(
                {
                    "plugin": {"name": plugin.PLUGIN_NAME},
                    "model_params": model.params,
                    "model_state_dict": model.state_dict(),
                },
                path,
            )
            restored = plugin.load_model(path).eval()
            torch.testing.assert_close(restored(_batch("cpu")), model(_batch("cpu")))
            exported = plugin.export_model(restored, path.with_suffix(".txt"))
            _, ints, reals, tensors = _read_export(exported)
            self.assertEqual(ints["smooth_message_cutoff"], 1)
            self.assertEqual(reals["message_support_limit"], 2.0)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(tensors[key], value, rtol=0, atol=0)

    def test_support_scales_each_center_after_normalization(self):
        for order in (0, 2):
            with self.subTest(order=order):
                model = _model(
                    "cpu", state_l_max=order, smooth_message_cutoff=True, message_support_limit=0.5
                )
                block = model.message_blocks[0]
                hidden = torch.randn(4, model.hidden_dim, dtype=torch.float64)
                center = torch.tensor([0, 1, 0, 2])
                neighbor = torch.tensor([1, 2, 3, 0])
                cutoff = hidden.new_tensor([0.3, 0.9, 0.4, 0.0], requires_grad=True)
                # Hold the gates fixed to isolate the envelope derivative.
                gates = hidden.new_ones((4, block.message_groups))
                actual = block._scalar_message(hidden, center, neighbor, gates, cutoff)
                values = block.value_projection(hidden)
                aggregate = torch.stack(
                    (values[1] + values[3], values[2], values[0], torch.zeros_like(values[0]))
                )
                # Atom 0 has t = (0.3² + 0.4²)/0.5. Atom 1 saturates.
                # Atoms 2 and 3 have a zero-weight edge and no edge, respectively.
                weight = hidden.new_tensor([0.875, 1.0, 0.0, 0.0])
                normalized = block.message_norm(aggregate)
                torch.testing.assert_close(actual, normalized * weight[:, None])
                # At t = 0.5 and limit = 0.5, dg/dc = 3c on the two edges of atom 0.
                grad, = torch.autograd.grad(actual.sum(), cutoff)
                expected_grad = normalized[0].sum() * cutoff.new_tensor([0.9, 0.0, 1.2, 0.0])
                torch.testing.assert_close(grad, expected_grad)

    def test_last_neighbor_decay_and_energy_difference(self):
        device = _device()
        for order, channels in ((0, 0), (0, 3), (2, 3)):
            with self.subTest(order=order, channels=channels):
                config = dict(state_l_max=order, angular_channels=channels)
                base = _model(device, **config).eval()
                smooth = _model(device, smooth_message_cutoff=True, **config).eval()
                smooth.load_state_dict(base.state_dict(), strict=True)
                batch = _batch(device, empty=True)
                batch["radial_neighbors"][0, 0] = 1
                batch["radial_neighbors"][1, 0] = 0
                batch["positions"][:2] = 0
                rc = smooth.params["message_cutoff"]
                batch["positions"][1, 0] = rc - 0.03
                before = base(batch)["forces"][1, 0]
                after = smooth(batch)["forces"][1, 0]
                self.assertLess(after.abs().item(), before.abs().item() * 0.05)

                # Check a nonsaturated point where the envelope derivative matters.
                batch["positions"][1, 0] = rc - 0.35
                force = smooth(batch)["forces"][1, 0]
                shift = torch.zeros_like(batch["positions"])
                shift[1, 0] = 1e-5
                plus = _energy(smooth, {**batch, "positions": batch["positions"] + shift})
                minus = _energy(smooth, {**batch, "positions": batch["positions"] - shift})
                torch.testing.assert_close(force, (minus - plus) / 2e-5, atol=1e-8, rtol=1e-6)

                batch["positions"][1, 0] = rc
                endpoint = smooth(batch)
                batch["radial_neighbors"].fill_(-1)
                torch.testing.assert_close(endpoint, smooth(batch), rtol=0, atol=1e-12)

    def test_symmetry_and_training_derivatives(self):
        device = _device()
        batch = _batch(device)
        reflection = torch.eye(3, device=device, dtype=torch.float64).flip(0)
        for order in (0, 2):
            with self.subTest(order=order):
                options = dict(state_l_max=order, message_cutoff=3.0, smooth_message_cutoff=True)
                model = _model(device, **options).eval()
                result = model(batch)
                for key, expected in _geometry_reference(model, batch).items():
                    torch.testing.assert_close(result[key], expected, rtol=2e-7, atol=2e-8)
                reflected = model(_transform(batch, reflection))
                torch.testing.assert_close(reflected["energy"], result["energy"])
                torch.testing.assert_close(reflected["forces"], result["forces"] @ reflection.T)
                _check_force_loss_parameter_gradients_match_complete_geometry_graph(
                    device, **options
                )


if __name__ == "__main__":
    unittest.main()
