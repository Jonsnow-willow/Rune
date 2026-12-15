"""ASE graph replay with changing edge counts, species and output requests."""

from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from ase import Atoms

from rune.potential import plugin
from test_mobius_equivariant import _model


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class ASEGraphTests(unittest.TestCase):
    def calculators(self, *, triton=False, state_l_max=4, channels=32):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "tiny.pt"
        model = _model(
            "cpu",
            state_l_max=state_l_max,
            message_layers=1,
            zbl=[1.0, 2.0],
            hidden_dim=64,
            message_groups=2,
            angular_channels=channels,
            l_max_5body=1,
            has_q_112=1,
        ).eval()
        torch.save(
            dict(
                plugin={"name": plugin.PLUGIN_NAME},
                model_params=model.params,
                model_state_dict=model.state_dict(),
            ),
            path,
        )
        ref = plugin.build_calculator(path, device="cuda")
        graph = plugin.build_calculator(
            path, device="cuda", skin=0.5, cuda_graph=True, triton=triton
        )
        return ref, graph

    def compare(self, ref, graph, atoms, properties=("forces", "stress")):
        ref.calculate(atoms, properties)
        graph.calculate(atoms, properties)
        self.assertEqual(set(ref.results), set(graph.results))
        for name, value in ref.results.items():
            np.testing.assert_allclose(
                graph.results[name], value, rtol=2e-9, atol=2e-10
            )

    def check_trajectory(self, triton, state_l_max=4, channels=32):
        ref, graph = self.calculators(triton=triton, state_l_max=state_l_max, channels=channels)
        if triton:
            self.assertEqual(graph.triton_plan["angular_channels"], channels)
            if state_l_max:
                self.assertEqual(graph.triton_plan["transport"], ["triton"] * state_l_max)
            else:
                self.assertEqual(graph.triton_plan["vector"], "triton")
        atoms = Atoms(
            "FeCFe",
            positions=[[0, 0, 0], [4.36, 0, 0], [0.4, 1.2, 0.5]],
            cell=[12, 12, 12],
            pbc=True,
        )
        # Shrink both active lists, then grow them inside the same capacity.
        for x in (4.36, 4.43, 4.85, 4.34):
            atoms.positions[1, 0] = x
            self.compare(ref, graph, atoms)
        atoms[0].symbol = "C"
        atoms.cell[0, 0] = 8.7
        self.compare(ref, graph, atoms)
        self.assertEqual(graph._graphs.hits, 4)
        self.compare(ref, graph, atoms, ["energy"])
        self.compare(ref, graph, atoms, ["energy"])
        self.assertEqual(len(graph._graphs.frames), 2)
        self.assertEqual(graph._graphs.hits, 5)
        # No space for a third graph, and an isolated atom has no edges.
        self.compare(ref, graph, atoms[:2])
        self.compare(ref, graph, atoms[:1])
        self.assertEqual(graph._graphs.fallbacks, 2)
        self.compare(ref, graph, atoms)
        self.assertEqual(graph._graphs.hits, 6)
        # With the same N a much smaller cell can exceed both edge capacities.
        dense = atoms.copy()
        dense.set_cell([3.9, 4.1, 4.3], scale_atoms=True)
        self.compare(ref, graph, dense)
        self.assertEqual(graph._graphs.fallbacks, 3)
        self.compare(ref, graph, atoms)
        self.assertEqual(graph._graphs.hits, 7)
        graph.reset()
        self.assertEqual(graph._graphs.frames, [])

    def test_force_and_stress_from_replayed_energies(self):
        _, calc = self.calculators()
        atoms = Atoms(
            "FeCFe",
            positions=[[0, 0, 0], [1.6, 0.1, 0], [0.2, 1.8, 0.3]],
            cell=[[5.8, 0, 0], [0.3, 5.9, 0], [0, 0.2, 6.1]],
            pbc=True,
        )
        atoms.calc = calc
        force = atoms.get_forces()[1, 0]
        stress = atoms.get_stress()[0]
        pos, cell = atoms.positions.copy(), atoms.cell.copy()
        step = 1e-5
        energies = []
        for dx in (-step, step):
            atoms.positions[1, 0] = pos[1, 0] + dx
            energies.append(atoms.get_potential_energy())
        self.assertAlmostEqual(
            force, (energies[0] - energies[1]) / (2 * step), delta=2e-6
        )
        energies.clear()
        for strain in (-step, step):
            transform = np.diag([1.0 + strain, 1.0, 1.0])
            atoms.set_cell(cell @ transform)
            atoms.positions[:] = pos @ transform
            energies.append(atoms.get_potential_energy())
        self.assertAlmostEqual(
            stress, (energies[1] - energies[0]) / (2 * step * cell.volume), delta=2e-7
        )
        self.assertEqual(calc._graphs.hits, 3)
        self.assertEqual(calc._graphs.fallbacks, 0)

    def test_replay_eager_and_reset(self):
        self.check_trajectory(False)

    @unittest.skipUnless(find_spec("triton"), "requires Triton")
    def test_fused_replay(self):
        if torch.cuda.get_device_capability()[0] < 8 or torch.version.hip:
            self.skipTest("requires NVIDIA SM80 or newer")
        for order, channels in ((0, 32), (0, 24), (4, 32), (4, 48), (4, 64)):
            with self.subTest(state_l_max=order, channels=channels):
                self.check_trajectory(True, order, channels)
