"""Check the optional GPUMD v5.9.1 total-virial permission."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
from ase.build import bulk
from ase.io import write

from rune.potential.export import export_model
from rune.potential.install_gpumd import install_gpumd
from rune.potential.plugin import load_model
from test_mobius_gpumd import write_minimal_gpumd_tree


class TotalVirialInstallerTests(unittest.TestCase):
    def test_supported_optional_hook(self):
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            write_minimal_gpumd_tree(root)
            main = root / "src/main_gpumd/main.cu"
            main.write_text('  printf("*                   version 5.9.1                             *\\n");')
            measure = root / "src/measure/measure.cuh"
            measure.parent.mkdir()
            measure.write_text("class Measure {\nprivate:\n  std::vector<std::unique_ptr<Action>> actions_;\n};")
            run = root / "src/main_gpumd/run.cu"
            run.write_text(run.read_text() +
                           '#include <chrono>\n'
                           '  measure.pre_run(number_of_steps, time_step, integrate, group, atom, box, force);\n'
                           '    measure.pre_force(step, time_step, integrate, group, atom, box, force);\n'
                           '    compute_force();\n')
            install_gpumd(root)
            self.assertIn("RUNE_MOBIUS_TOTAL_VIRIAL", run.read_text())
            self.assertIn("step+1<number_of_steps", run.read_text())
            self.assertIn("EnsembleType::NVE", run.read_text())
            self.assertIn("force.set_mobius_total_virial(false)", run.read_text())
            self.assertIn("mobius_allows_total_virial", measure.read_text())
            initial = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
            install_gpumd(root)
            self.assertEqual(initial, {p.relative_to(root): p.read_bytes()
                                       for p in root.rglob("*") if p.is_file()})

    def test_missing_or_unknown_interface_keeps_per_atom(self):
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            write_minimal_gpumd_tree(root)
            install_gpumd(root)
            run = root / "src/main_gpumd/run.cu"
            self.assertNotIn("RUNE_MOBIUS_TOTAL_VIRIAL", run.read_text())


@unittest.skipUnless(os.environ.get("RUNE_GPUMD_FP32_BINARY") and
                     os.environ.get("RUNE_GPUMD_TEST_TOTAL_VIRIAL") == "1",
                     "Requires FP32 GPUMD with the optional total virial hook")
class TotalVirialTests(unittest.TestCase):
    def test_thermo_and_per_atom_after_stage_transition(self):
        atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((5, 5, 5))
        atoms.rattle(stdev=.05, seed=17)
        weights = Path(__file__).resolve().parents[1] / "models/mobius-oam-earth/model.pt"
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            export_model(load_model(weights, device="cpu"), root / "mobius.txt")
            write(root / "model.xyz", atoms, format="extxyz")
            (root / "run.in").write_text(
                "potential mobius.txt\nvelocity 300 seed 12345\n"
                "time_step .1\nensemble nve\ndump_thermo 1\nrun 3\n"
                "ensemble nve\ndump_thermo 1\n"
                "dump_xyz 1 native.xyz precision double force potential virial\nrun 2\n")

            def evaluate(enabled, walk):
                for filename in ("thermo.out", "native.xyz"):
                    (root / filename).unlink(missing_ok=True)
                environment = dict(os.environ, RUNE_MOBIUS_TOTAL_VIRIAL=str(int(enabled)),
                                   RUNE_MOBIUS_SPLINE="0", RUNE_MOBIUS_EARTH_WALK=str(int(walk)))
                result = subprocess.run([os.environ["RUNE_GPUMD_FP32_BINARY"]], cwd=root,
                                        env=environment, timeout=120, text=True,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                self.assertEqual(result.returncode, 0, result.stdout[-4000:])
                self.assertEqual(result.stdout.count("total virial enabled"), int(enabled))
                thermo = np.loadtxt(root / "thermo.out")
                lines = (root / "native.xyz").read_text().splitlines()
                frames = []
                for first in range(0, len(lines), len(atoms)+2):
                    frames.append([[float(x) for x in l.split()[1:]]
                                   for l in lines[first+2:first+len(atoms)+2]])
                return thermo, np.asarray(frames)

            thermo_reference, atom_reference = evaluate(False, False)
            self.assertEqual(thermo_reference.shape, (5, 18))
            self.assertEqual(atom_reference.shape[0], 2)
            for walk in (False, True):
                with self.subTest(walk=walk):
                    thermo_actual, atom_actual = evaluate(True, walk)
                    np.testing.assert_allclose(thermo_actual, thermo_reference, rtol=1e-4, atol=1e-3)
                    np.testing.assert_allclose(atom_actual, atom_reference, rtol=1e-4, atol=1e-3)
