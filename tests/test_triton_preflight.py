"""Preflight must finish before any training update or graph capture."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

import torch

from rune.potential.layers import RMSNorm
from rune.training import triton_preflight as jit
from test_mobius_equivariant import _model


LOSS = dict(energy=1.0, forces=1.0, virial=0.1)


class _CompilerError(Exception):
    pass


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.model = _model(
            "cpu", state_l_max=0, hidden_dim=64, angular_channels=32, message_layers=1
        )

    def check_flags(self, messages, descriptors):
        self.assertEqual(self.model.descriptor.angular.fused, descriptors)
        self.assertEqual(self.model.descriptor.angular.compact_messages, messages)
        for block in self.model.message_blocks:
            self.assertEqual(block.fuse_scalar, messages)
            self.assertEqual(block.fuse_angular, messages)
        for layer in self.model.modules():
            if isinstance(layer, RMSNorm):
                self.assertEqual(layer.fused, messages)

    def test_unsupported_resets_all_flags_without_import(self):
        with patch.object(self.model, "_supports_triton", return_value=True):
            jit.set_fusion(self.model, messages=True, descriptors=True)
        self.check_flags(True, True)
        with patch.object(jit, "_compiler_errors", side_effect=AssertionError):
            reasons = jit.preflight(self.model, messages=True, descriptors=True, loss=LOSS)
        self.assertEqual(set(reasons), {"messages", "descriptors"})
        self.check_flags(False, False)

    def test_compiler_import_failure(self):
        with (
            patch.object(self.model, "_supports_triton", return_value=True),
            patch.object(jit, "_compiler_errors", side_effect=ImportError("unavailable")),
        ):
            reasons = jit.preflight(self.model, messages=False, descriptors=True, loss=LOSS)
        self.assertEqual(set(reasons), {"descriptors"})
        self.check_flags(False, False)

    def test_compile_error_only_disables_failing_kernel_family(self):
        for messages, descriptors in ((True, False), (False, True), (False, False)):
            def exercise(model, loss):
                if model.descriptor.angular.fused and not descriptors:
                    raise _CompilerError("descriptor compiler failure")
                if model.descriptor.angular.compact_messages and not messages:
                    raise _CompilerError("message compiler failure")

            with (
                self.subTest(messages=messages, descriptors=descriptors),
                patch.object(self.model, "_supports_triton", return_value=True),
                patch.object(jit, "_compiler_errors", return_value=(_CompilerError,)),
                patch.object(jit, "_exercise", side_effect=exercise),
            ):
                reasons = jit.preflight(self.model, messages=True, descriptors=True, loss=LOSS)
                self.check_flags(messages, descriptors)
                self.assertEqual("descriptors" in reasons, not descriptors)
                self.assertEqual("messages" in reasons, not messages)

    def test_fatal_error_not_retried_or_hidden(self):
        self.model.eval()
        for cls in (torch.cuda.OutOfMemoryError, FloatingPointError, RuntimeError):
            with (
                self.subTest(cls=cls),
                patch.object(self.model, "_supports_triton", return_value=True),
                patch.object(jit, "_compiler_errors", return_value=(_CompilerError,)),
                patch.object(jit, "_exercise", side_effect=cls("fatal")) as exercise,
            ):
                with self.assertRaisesRegex(cls, "fatal"):
                    jit.preflight(self.model, messages=True, descriptors=True, loss=LOSS)
                exercise.assert_called_once()
                self.assertFalse(self.model.training)

    def test_nonfinite_gradient_is_fatal(self):
        self.model.q_scaler.fill_(float("nan"))
        with self.assertRaises(FloatingPointError):
            jit._exercise(self.model, LOSS)

    @unittest.skipUnless(
        torch.cuda.is_available() and find_spec("triton"), "requires CUDA and Triton"
    )
    def test_real_probe_preserves_training_state(self):
        if torch.version.hip or torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("requires NVIDIA SM80 or newer")
        for order, depth in ((0, 0), (4, 0), (0, 1), (4, 1)):
            with self.subTest(order=order, depth=depth):
                model = _model(
                    "cuda", hidden_dim=64, state_l_max=order, message_layers=depth,
                    angular_channels=32, has_q_112=1, l_max_5body=1,
                ).float().eval()
                model.output_norm.train()
                modes = [layer.training for layer in model.modules()]
                model.q_scaler.fill_(0.5)
                state = {k: v.clone() for k, v in model.state_dict().items()}
                param = next(model.parameters())
                param.grad = torch.ones_like(param)
                cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
                failures = jit.preflight(
                    model, messages=bool(depth), descriptors=True, loss=LOSS
                )
                self.assertEqual(failures, {})
                self.assertEqual(modes, [layer.training for layer in model.modules()])
                torch.testing.assert_close(model.state_dict(), state, rtol=0, atol=0)
                self.assertTrue(torch.equal(cpu_rng, torch.get_rng_state()))
                self.assertTrue(torch.equal(gpu_rng, torch.cuda.get_rng_state()))
                self.assertTrue(torch.equal(param.grad, torch.ones_like(param)))
                self.assertTrue(all(p.grad is None for p in list(model.parameters())[1:]))
