"""Geometry, locality and checkpoint checks for Möbius Local EQ."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write
import numpy as np
import torch

from rune.cli.run import main
from rune.mobius.interface.batch import BatchBuilder
from rune.mobius.plugin import build_calculator, build_model, export_model, load_model, resolve_params
from rune.runtime.checkpoint import read_checkpoint


_CONFIG = dict(
    elements=["Fe", "C"], hidden_dim=9, blocks=1, ffn_dim=12,
    message_mode="local_equivariant", message_layers=0,
    equivariant_channels=3, equivariant_l_max=3,
    rcut_radial=3.0, rcut_angular=2.9,
    n_max_radial=1, n_max_angular=1, basis_size_radial=2, basis_size_angular=2,
)


def _model():
    torch.manual_seed(20261130)
    return build_model(resolve_params(_CONFIG)).double().eval()


def _atoms():
    return Atoms(
        "FeCFe",
        scaled_positions=[[0.1, 0.2, 0.3], [0.7, 0.25, 0.4], [0.4, 0.9, 0.6]],
        cell=[[2.7, 0.2, 0.1], [0.0, 3.8, 0.3], [0.1, 0.0, 4.1]],
        pbc=True,
    )


def _batch(model, atoms):
    return BatchBuilder(model.params, torch.device("cpu"), torch.float64).build(
        atoms, compute_forces=True, compute_virial=True,
    )


def _transform(batch, matrix):
    result = dict(batch)
    for key in ("positions", "radial_offsets", "angular_offsets"):
        result[key] = batch[key] @ matrix.T
    return result


def _atomic_energies(model, batch, state, moments):
    return model._atomic_energies(
        state.values, batch["types"], state.radial.center, state.radial.neighbor,
        state.radial.vectors, moments=moments,
    )


def train_local_equivariant_checkpoint(run):
    """Run one CPU training epoch and return a Local EQ checkpoint for native tests."""
    model_config = [f"{key} = {value!r}" for key, value in _CONFIG.items()]
    config = [
        '[model]', 'plugin = "rune.mobius"', '[model.params]', *model_config,
        '[data]', 'batch_size = 1', '[optimizer]', 'epochs = 1',
        '[runtime]', 'device = "cpu"', 'export_every = 1',
    ]
    (run / "rune.toml").write_text("\n".join(config))
    frames = []
    for distance in (1.0, 1.4):
        atoms = Atoms("FeC", positions=[[0, 0, 0], [distance, 0.1, 0]], cell=[8, 8, 8])
        atoms.calc = SinglePointCalculator(
            atoms, energy=distance**2, forces=[[0, 0, 0]] * 2, stress=[0] * 6,
        )
        frames.append(atoms)
    write(run / "train.xyz", frames, format="extxyz")

    with redirect_stdout(io.StringIO()):
        main(["train", str(run)])
    return run / "checkpoints" / "last.pt"


class MobiusLocalEquivariantTests(unittest.TestCase):
    def test_rotation_transforms_energy_force_and_virial(self):
        model = _model()
        batch = _batch(model, _atoms())
        rotation = batch["positions"].new_tensor([
            [-3, 4, 12], [12, -3, 4], [4, 12, -3],
        ]) / 13
        with torch.no_grad():
            actual = model(batch)
            rotated = model(_transform(batch, rotation))
            energy_only = model({**batch, "compute_forces": False, "compute_virial": False})
        for key in ("energy", "energies"):
            torch.testing.assert_close(rotated[key], actual[key], rtol=3e-6, atol=3e-7)
            torch.testing.assert_close(energy_only[key], actual[key], rtol=0, atol=0)
        torch.testing.assert_close(
            rotated["forces"], actual["forces"] @ rotation.T, rtol=3e-6, atol=3e-7,
        )
        torch.testing.assert_close(
            rotated["virial"].reshape(3, 3),
            rotation @ actual["virial"].reshape(3, 3) @ rotation.T,
            rtol=3e-6, atol=3e-7,
        )

    def test_force_and_virial_include_direct_angular_moment_derivatives(self):
        model = _model()
        batch = _batch(model, _atoms())
        actual = model(batch)
        positions = batch["positions"].detach().requires_grad_(True)
        strain = positions.new_zeros((3, 3), requires_grad=True)
        deformation = torch.eye(3, dtype=positions.dtype) + strain
        moved = _transform({**batch, "positions": positions}, deformation)
        state = model.descriptor.compute_state(moved, track_geometry=True)
        energy = _atomic_energies(model, moved, state, state.angular.moments).sum()
        position_gradient, strain_gradient = torch.autograd.grad(energy, (positions, strain))
        torch.testing.assert_close(actual["forces"], -position_gradient, rtol=2e-7, atol=2e-8)
        torch.testing.assert_close(
            actual["virial"], -strain_gradient.reshape(1, 9), rtol=2e-7, atol=2e-8,
        )

    def test_angular_state_changes_energy_without_neighbor_feature_exchange(self):
        model = _model()
        self.assertEqual(len(model.message_blocks), 0)
        atoms = Atoms("FeCFe", positions=[[0, 0, 0], [2, 0, 0], [4, 0.1, 0]])
        before = model(_batch(model, atoms))["energies"]
        atoms.positions[2, 1] += 0.5
        batch = _batch(model, atoms)
        after = model(batch)["energies"]
        torch.testing.assert_close(after[0], before[0], rtol=0, atol=0)
        self.assertGreater((after[1] - before[1]).abs().item(), 1e-7)

        state = model.descriptor.compute_state(batch)
        moments = state.angular.moments
        with torch.no_grad():
            full = _atomic_energies(model, batch, state, moments)
            zeroed = _atomic_energies(model, batch, state, torch.zeros_like(moments))
        self.assertGreater((full - zeroed).abs().max().item(), 1e-7)

    def test_local_equivariant_mode_rejects_nonzero_message_layers(self):
        with self.assertRaisesRegex(ValueError, "message_layers"):
            resolve_params({**_CONFIG, "message_layers": 1})

    def test_training_and_resume_keep_checkpoint_and_native_export(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            checkpoint_path = train_local_equivariant_checkpoint(run)
            # Resume an actual optimizer, scheduler and RNG state with an old
            # parameter dictionary, including its inactive scalar-vector width.
            old_checkpoint = read_checkpoint(checkpoint_path)
            legacy = dict(old_checkpoint["model_params"])
            legacy["equivariant_l_max"] = legacy.pop("state_l_max")
            legacy["equivariant_channels"] = legacy.pop("angular_channels")
            legacy.update(message_mode="local_equivariant", vector_channels=8)
            old_checkpoint["model_params"] = legacy
            torch.save(old_checkpoint, checkpoint_path)
            with redirect_stdout(io.StringIO()):
                main(["train", str(run), "--resume", str(checkpoint_path), "--epochs", "2"])

            checkpoint = read_checkpoint(checkpoint_path)
            self.assertEqual(checkpoint["epoch"], 2)
            optimizer_steps = {
                int(state["step"])
                for state in checkpoint["optimizer_state_dict"]["state"].values()
            }
            self.assertEqual(optimizer_steps, {4})
            restored = load_model(checkpoint_path, device="cpu")
            for params in (restored.params, checkpoint["model_params"],
                           checkpoint["run_config"]["model"]["params"]):
                self.assertEqual((params["state_l_max"], params["message_layers"],
                                  params["angular_channels"]), (3, 0, 3))
                self.assertTrue({"message_mode", "vector_channels", "equivariant_channels",
                                 "equivariant_l_max", "eq_kernel_version"}.isdisjoint(params))
            self.assertEqual(resolve_params(checkpoint["run_config"]["model"]["params"]),
                             checkpoint["model_params"])
            for key, value in restored.state_dict().items():
                torch.testing.assert_close(value, checkpoint["model_state_dict"][key], rtol=0, atol=0)
            self.assertTrue((run / "exports" / "mobius_epoch_1.txt").is_file())
            self.assertTrue((run / "exports" / "mobius_epoch_2.txt").is_file())

            atoms = _atoms()
            atoms.calc = build_calculator(checkpoint_path, device="cpu", compute_stress=True)
            for values, shape in (
                (atoms.get_potential_energy(), ()),
                (atoms.get_forces(), (len(atoms), 3)),
                (atoms.get_stress(), (6,)),
            ):
                self.assertEqual(np.shape(values), shape)
                self.assertTrue(np.isfinite(values).all())

            native_model = export_model(restored, run / "mobius.txt")
            text = native_model.read_text()
            self.assertIn("\nschema 3\n", text)
            self.assertIn("\nstate_l_max 3\n", text)
            self.assertNotIn("\nmessage_mode ", text)
            self.assertEqual(native_model.read_bytes(), (run / "exports" / "mobius.txt").read_bytes())


if __name__ == "__main__":
    unittest.main()
