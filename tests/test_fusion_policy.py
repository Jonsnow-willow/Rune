"""Shape selection is testable without a GPU or a Triton installation."""

import unittest
from unittest.mock import patch

from test_mobius_equivariant import _model


class FusionPolicyTests(unittest.TestCase):
    def select(self, **kwargs):
        model = _model("cpu", **kwargs)
        before = tuple(model.state_dict())
        with patch.object(model, "_supports_triton", return_value=True):
            model.enable_triton_messages()
            model.enable_triton_descriptors()
        self.assertEqual(tuple(model.state_dict()), before)
        return model

    def test_independent_row_limits_and_reset(self):
        model = self.select(hidden_dim=514, angular_channels=129, state_l_max=0)
        plan = model.triton_plan()
        self.assertIn("group exceeds", plan["scalar"])
        self.assertIn("channels exceed", plan["vector"])
        self.assertEqual(plan["message_basis"], "triton")
        self.assertEqual(plan["edge_silu_double_backward"], "triton")
        self.assertTrue(model.descriptor.angular.compact_messages)
        model.enable_triton_messages(False)
        self.assertFalse(model.descriptor.angular.compact_messages)
        for layer in model.message_blocks:
            self.assertFalse(layer.fuse_silu or layer.fuse_basis or layer.fuse_probes)
        self.assertEqual(model.triton_plan()["descriptor_harmonics"], "triton")

    def test_odd_width_and_partial_higher_orders(self):
        model = self.select(hidden_dim=34, angular_channels=137, l_max=8, state_l_max=5,
                            message_dim=19, message_layers=3, message_basis_size=33,
                            activation="gelu", basis_size_angular=32)
        plan = model.triton_plan()
        self.assertEqual(plan["scalar"], "triton")
        self.assertEqual(plan["group_width"], 17)
        self.assertIn("outside", plan["message_basis"])
        self.assertIn("outside", plan["angular_basis"])
        self.assertEqual(plan["radial_basis"], "triton")
        self.assertEqual(plan["edge_silu_double_backward"], "not applicable")
        for name in ("probes", "transport"):
            self.assertEqual(plan[name][:4], ["triton"] * 4)
            self.assertIn("higher order", plan[name][4])
        self.assertNotIn("edge_silu_double_backward", model.eval().triton_plan())

    def test_no_vectors_local_and_scalar_only(self):
        for order in (0, 4):
            model = self.select(message_layers=0, state_l_max=order)
            self.assertNotIn("scalar", model.triton_plan())
            self.assertFalse(model.descriptor.angular.compact_messages)
        model = self.select(state_l_max=0, angular_channels=0, hidden_dim=128)
        self.assertNotIn("vector", model.triton_plan())
        self.assertEqual(model.triton_plan()["scalar"], "triton")
        self.assertEqual(model.triton_plan()["rms_norm"], "triton")
        self.assertNotEqual(model.eval().triton_plan()["rms_norm"], "triton")
