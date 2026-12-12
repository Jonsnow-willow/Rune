"""Exercise ASE's public property cache against the dense FP64 model."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from ase import Atom, Atoms
from ase.calculators.calculator import PropertyNotImplementedError
from ase.stress import full_3x3_to_voigt_6_stress

from rune.potential import plugin
from rune.potential.interface.batch import BatchBuilder
from test_mobius_equivariant import _model


class ASEInferenceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "model.pt"
        self.model = _model("cpu", message_layers=1, zbl=[1.0, 2.0]).eval()
        torch.save(
            dict(
                plugin={"name": plugin.PLUGIN_NAME},
                model_params=self.model.params,
                model_state_dict=self.model.state_dict(),
            ),
            self.path,
        )
        self.atoms = Atoms(
            "FeCFe",
            positions=[[0, 0, 0], [4.81, 0, 0], [0.4, 1.2, 0.5]],
            cell=[[10, 0, 0], [0.2, 4.31, 0], [0.3, 0.2, 5.2]],
            pbc=True,
        )

    def attach(self, **kwargs):
        calc = plugin.build_calculator(self.path, device="cpu", **kwargs)
        self.atoms.calc = calc
        self.calls = []

        def record(module, args):
            batch = args[0]
            self.calls.append((batch["compute_forces"], batch["compute_virial"]))

        hook = calc.model.register_forward_pre_hook(record)
        self.addCleanup(hook.remove)

    def assert_dense(self):
        atoms = self.atoms
        builder = BatchBuilder(self.model.params, torch.device("cpu"), torch.float64)
        batch = builder.build(atoms, compute_forces=True, compute_virial=True)
        with torch.no_grad():
            expected = self.model(batch)
        stress = -expected["virial"][0].numpy().reshape(3, 3) / atoms.get_volume()
        with torch.inference_mode():
            energy = atoms.get_potential_energy()
            forces = atoms.get_forces()
            actual_stress = atoms.get_stress()
        self.assertEqual(energy, atoms.get_potential_energy(force_consistent=True))
        self.assertEqual(forces.dtype, np.float64)
        for actual, reference in (
            (energy, expected["energy"][0].item()),
            (forces, expected["forces"].numpy()),
            (actual_stress, full_3x3_to_voigt_6_stress(stress)),
        ):
            np.testing.assert_allclose(actual, reference, rtol=1e-11, atol=1e-11)

    def test_default_energy_only_and_derivative_cache(self):
        self.attach()
        atoms = self.atoms
        atoms.get_potential_energy()
        self.assertEqual(self.calls, [(False, False)])
        atoms.get_forces()
        atoms.get_stress()
        self.assert_dense()
        self.assertEqual(self.calls, [(False, False), (True, True)])
        atoms.positions[0, 1] += 0.03
        atoms.get_stress()
        self.assert_dense()
        self.assertEqual(self.calls, [(False, False), (True, True), (True, True)])

    def test_prefetch_tracks_geometry_and_species(self):
        self.attach(skin=0.3, prefetch_forces=True)
        atoms = self.atoms
        # Cross the 4.8 and 4.4 angstrom cutoffs between list rebuilds.
        for x in (4.81, 4.74, 4.42, 4.35):
            atoms.positions[1, 0] = x
            self.assert_dense()
        atoms.cell[1, 1] += 0.02
        self.assert_dense()
        atoms[1].symbol = "Fe"
        self.assert_dense()
        atoms.append(Atom("C", [2, 0.5, 0.1]))
        self.assert_dense()
        atoms[0].symbol = "He"
        with self.assertRaisesRegex(ValueError, "not supported"):
            atoms.get_forces()
        self.assertEqual(atoms.calc.results, {})
        atoms[0].symbol = "Fe"
        self.assert_dense()
        self.assertEqual(self.calls, [(True, True)] * 8)

    def test_prefetch_respects_stress_availability(self):
        atoms = self.atoms
        self.attach(prefetch_forces=True, compute_stress=False)
        atoms.get_potential_energy()
        atoms.get_forces()
        with self.assertRaises(PropertyNotImplementedError):
            atoms.get_stress()
        self.assertEqual(self.calls, [(True, False)])

        self.attach(prefetch_forces=True)
        for cell, pbc in (([10, 5, 0], [True, True, False]), ([0, 0, 0], False)):
            atoms.set_cell(cell)
            atoms.set_pbc(pbc)
            atoms.get_potential_energy()
            self.assertTrue(np.isfinite(atoms.get_forces()).all())
            self.assertNotIn("stress", atoms.calc.results)
            with self.assertRaises(ValueError):
                atoms.get_stress()
        self.assertEqual(self.calls, [(True, False)] * 2)


if __name__ == "__main__":
    unittest.main()
