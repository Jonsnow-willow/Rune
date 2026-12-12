"""Check real-atom predictions and training derivatives across graph buckets."""

import unittest

import torch

from rune.datasets.buckets import pack_graph_batch
from rune.datasets.dataset import collate_fn
from rune.potential.descriptor import pair_coefficients
from test_mobius_equivariant import _batch, _model


class PackedPotentialTests(unittest.TestCase):
    def test_directed_pairs_share_gradients_across_repeated_edges(self):
        table = (
            torch.arange(24, dtype=torch.float64).reshape(2, 2, 2, 3).requires_grad_()
        )
        types = torch.tensor([0, 1, 0])
        center = torch.tensor([1, 1, 0, 2, 0, 0])
        neighbor = torch.tensor([0, 2, 1, 0, 1, 0])
        reference = table[types[center], types[neighbor]]
        actual = pair_coefficients(table, types, center, neighbor)
        torch.testing.assert_close(actual, reference)

        def derivatives(rows):
            (first,) = torch.autograd.grad(rows.pow(3).sum(), table, create_graph=True)
            (second,) = torch.autograd.grad(first.sum(), table)
            return first, second

        torch.testing.assert_close(derivatives(actual), derivatives(reference))

    def test_padding_beyond_message_cutoff_has_finite_gradients(self):
        model = (
            _model("cpu", rcut_radial=8.0, message_cutoff=2.0, message_basis_size=32)
            .float()
            .train()
        )
        sample = _batch("cpu", dtype=torch.float32)
        batch = collate_fn([{**sample, "n_atoms": 4}])
        _, packed = pack_graph_batch(batch, [(5, 30, 30)], model.params)
        prediction = model(packed)
        # A masked dummy with an overflowing basis can poison shared weights.
        loss = prediction["energy"][0] + prediction["forces"][:4].abs().sum()
        loss.backward()
        self.assertTrue(torch.isfinite(prediction["energy"]).all())
        for param in model.parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all())

    def test_padding_preserves_predictions_gradients_and_descriptor_range(self):
        model = _model("cpu", zbl=[1.0, 2.0]).train()
        first, second = _batch("cpu"), _batch("cpu")
        second["positions"] *= 0.9
        batch = collate_fn([{**x, "n_atoms": len(x["types"])} for x in (first, second)])
        n, b = len(batch["types"]), batch["batch_size"]
        radial = model.descriptor.compute_state(batch).radial
        zbl = model.zbl(batch["types"], radial.center, radial.neighbor, radial.vectors)
        self.assertGreater(zbl.sum().item(), 0.0)

        def evaluate(data):
            prediction = model(data)
            real = {
                "energy": prediction["energy"][:b],
                "forces": prediction["forces"][:n],
                "virial": prediction["virial"][:b],
            }
            loss = sum(value.square().mean() for value in real.values())
            gradients = torch.autograd.grad(loss, model.parameters())
            minimum, maximum = model.compute_descriptor_min_max([data])
            return real, gradients, minimum, maximum

        reference = evaluate(batch)
        for bucket in ((n, 40, 40), (n, 49, 43), (n + 5, 55, 51)):
            with self.subTest(bucket=bucket):
                _, packed = pack_graph_batch(batch, [bucket], model.params)
                self.assertEqual(packed["num_real_atoms"], n)
                torch.testing.assert_close(
                    evaluate(packed), reference, rtol=1e-10, atol=1e-11
                )


if __name__ == "__main__":
    unittest.main()
