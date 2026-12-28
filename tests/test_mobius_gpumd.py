"""End-to-end native CUDA checks against the Python energy and its derivatives.

Set RUNE_GPUMD_BINARY to the separately built GPUMD executable. Optional
RUNE_GPUMD_TEST_ROOT retains every input/output for auditing. The native harness
uses the selected CUDA device architecture; RUNE_GPUMD_TEST_CUDA_ARCH can override
it (for example sm_80), including with CPU-only PyTorch. Without a binary, the
integration checks are skipped; the installer still runs on CPU.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from ase import Atoms
from ase.io import write
from ase.neighborlist import neighbor_list
import torch

from rune.potential.export import export_model
from rune.potential.install_gpumd import install_gpumd
from rune.potential.model import Mobius
from rune.potential.plugin import load_model, resolve_params


PUBLISHED_MODELS = (
    "mobius-oam-earth", "mobius-oam-mars", "mobius-oam-moon", "mobius-oam-titan",
)

ARCHITECTURES = {
    "local-invariant": (0, 0),
    "local-angular": (4, 0),
    "scalar-state-messages": (0, 2),
    "angular-state-messages": (4, 2),
}

# The FP64 build reproduces the Python reference to round-off. The FP32 build
# keeps the double reductions into GPUMD's outputs, so only the model math
# carries single-precision round-off; its tolerances are a priori bounds, not
# fitted to the observed deltas.
FP64_TOLERANCES = {"energy": (2.e-9, 2.e-9), "force": (2.e-9, 2.e-9),
                   "virial": (2.e-9, 2.e-9)}
FP32_TOLERANCES = {"energy": (1.e-4, 1.e-5), "force": (1.e-4, 1.e-4),
                   "virial": (1.e-3, 1.e-3)}


def write_minimal_gpumd_tree(root):
    (root / "src/force").mkdir(parents=True)
    (root / "src/main_gpumd").mkdir()
    (root / "src/force/force.cu").write_text(
        '#include "force.cuh"\nconst std::vector<std::string>& tokens;\n'
        '  if (strcmp(potential_name, "tersoff_1989") == 0) {}\n')
    (root / "src/force/force.cuh").write_text("class Force { public:\n  Force(void);\n};\n")
    (root / "src/main_gpumd/run.cu").write_text(
        'void Run::parse_one_keyword(const std::vector<std::string>& tokens)\n{\n}\n')
    (root / "CMakeLists.txt").write_text("add_executable(gpumd source.cu)\n")


def model_for(mode, **changes):
    state_order, layers = ARCHITECTURES[mode]
    config = dict(elements=["Fe", "C"], hidden_dim=8, ffn_dim=12, blocks=1,
                  message_layers=layers, message_dim=8,
                  message_groups=2, pair_dim=3, state_l_max=state_order, angular_channels=3,
                  message_basis_size=3, rcut_radial=3.8, rcut_angular=3.5,
                  n_max_radial=1, n_max_angular=1,
                  basis_size_radial=2, basis_size_angular=2,
                  l_max=4, l_max_4body=2, l_max_5body=1,
                  has_q_112=1, has_q_123=1, has_q_233=1, has_q_134=1,
                  max_neighbors_radial=128, max_neighbors_angular=128)
    config.update(changes)
    torch.manual_seed(20261021)
    model = Mobius(resolve_params(config)).double().eval()
    model.set_descriptor_scaler(torch.linspace(.7, 1.2, model.input_dim, dtype=torch.float64))
    return model


def exact_batch(atoms, params):
    """Build the periodic reference batch independently with float64 image shifts."""
    positions = np.asarray(atoms.positions, dtype=np.float64)
    batch = dict(positions=torch.tensor(positions),
                 types=torch.tensor([params["elements"].index(s) for s in atoms.symbols]),
                 n_atoms_per_structure=torch.tensor([len(atoms)]))
    for name in ("radial", "angular"):
        centers, neighbors, shifts = neighbor_list("ijS", atoms, params[f"rcut_{name}"])
        counts = np.bincount(centers, minlength=len(atoms))
        width = max(1, int(counts.max()))
        indices = np.full((len(atoms), width), -1, dtype=np.int64)
        offsets = np.zeros((len(atoms), width, 3), dtype=np.float64)
        slots = np.zeros(len(atoms), dtype=int)
        for i, j, shift in zip(centers, neighbors, shifts):
            indices[i, slots[i]] = j
            offsets[i, slots[i]] = shift @ np.asarray(atoms.cell)
            slots[i] += 1
        batch[f"{name}_neighbors"] = torch.tensor(indices)
        batch[f"{name}_offsets"] = torch.tensor(offsets)
    return batch


@contextmanager
def run_directory(name):
    root = os.environ.get("RUNE_GPUMD_TEST_ROOT")
    if root:
        path = Path(tempfile.mkdtemp(prefix=name + "-", dir=root))
        yield path
    else:
        with tempfile.TemporaryDirectory(prefix="mobius-gpumd-" + name) as value:
            yield Path(value)


class InstallerTests(unittest.TestCase):
    def test_optional_install_is_idempotent(self):
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            write_minimal_gpumd_tree(root)
            install_gpumd(root)
            initial = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
            install_gpumd(root)
            self.assertEqual(initial, {p.relative_to(root): p.read_bytes()
                                       for p in root.rglob("*") if p.is_file()})
            self.assertIn('option(GPUMD_MOBIUS "Build the RUNE Möbius potential" OFF)',
                          (root / "CMakeLists.txt").read_text())
            self.assertIn('option(GPUMD_MOBIUS_FP32 '
                          '"Evaluate the RUNE Möbius potential in single precision" OFF)',
                          (root / "CMakeLists.txt").read_text())
            self.assertIn("check_mobius_heat_current", (root / "src/main_gpumd/run.cu").read_text())

    def test_precision_option_is_installed_once(self):
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            write_minimal_gpumd_tree(root)
            install_gpumd(root)
            cmake = root / "CMakeLists.txt"
            original = cmake.read_text()
            cmake.write_text(original.partition("option(GPUMD_MOBIUS_FP32 ")[0].rstrip() + "\n")
            install_gpumd(root)
            install_gpumd(root)
            self.assertEqual(cmake.read_text().strip(), original.strip())

    @unittest.skipUnless(shutil.which("make"), "Make is required")
    def test_make_precision_switch_rebuilds_objects(self):
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            write_minimal_gpumd_tree(root)
            install_gpumd(root)
            src = root / "src"
            # Record the compiler flags in each object without requiring CUDA.
            (src / "makefile").write_text(
                "gpumd: force/force.o\n"
                "force/%.o: force/%.cu\n"
                "\t@echo $(CFLAGS) > $@\n"
            )
            for flag in (0, 1, 0):
                args = ["make", "-f", "makefile_mobius", "gpumd"]
                if flag:
                    args.append("MOBIUS_FP32=1")
                subprocess.run(args, cwd=src, check=True, capture_output=True)
                for source in (src / "force").rglob("*.cu"):
                    flags = source.with_suffix(".o").read_text().split()
                    self.assertIn("-DGPUMD_MOBIUS=1", flags)
                    self.assertEqual("-DMOBIUS_FP32=1" in flags, bool(flag))


class GPUMDRuns:
    """Model runs shared by the FP64 and FP32 native GPUMD build tests."""

    def run_model(self, model, atoms, name, steps=1, extra="", expect_failure=False,
                  velocities=None, time_step=.001, frames=None, edit_model_text=None,
                  binary=None, tolerances=None, native=None, precision="double"):
        binary = binary or os.environ["RUNE_GPUMD_BINARY"]
        tolerances = tolerances or FP64_TOLERANCES
        with run_directory(name) as path:
            model_path = export_model(model, path / "mobius.txt")
            if edit_model_text is not None:
                original = model_path.read_text()
                edited = edit_model_text(original)
                self.assertNotEqual(edited, original)
                model_path.write_text(edited)
            # Explicit velocities make the short MD test deterministic (A/fs).
            atoms = atoms.copy()
            atoms.set_array("vel", np.zeros((len(atoms), 3)) if velocities is None
                            else np.asarray(velocities, dtype=float))
            write(path / "model.xyz", atoms, format="extxyz")
            (path / "run.in").write_text(
                f"potential mobius.txt\nensemble nve\ntime_step {time_step}\n" + extra +
                "dump_xyz 1 native.xyz precision double force potential virial\n"
                f"run {steps}\n")
            result = subprocess.run([binary], cwd=path,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, timeout=120)
            (path / "gpumd.log").write_text(result.stdout)
            if expect_failure:
                self.assertNotEqual(result.returncode, 0, result.stdout)
                return result.stdout
            self.assertEqual(result.returncode, 0, result.stdout[-6000:])
            self.assertIn(
                f"{model.params['message_layers']} message layers, "
                f"state order {model.params['state_l_max']} ({precision} precision)", result.stdout,
            )
            lines = (path / "native.xyz").read_text().splitlines()
            self.assertEqual(len(lines), steps * (len(atoms)+2))
            errors = dict(energy=0., force=0., virial=0.)
            for step in range(steps):
                start = step*(len(atoms)+2)+2
                data = np.array([[float(v) for v in line.split()[1:]]
                                 for line in lines[start:start+len(atoms)]])
                frame = atoms.copy()
                frame.positions = data[:, :3]
                if frames is not None:
                    frames.append(frame)
                reference = model(exact_batch(frame, model.params))
                expected_e = reference["energies"].detach().numpy().reshape(-1)
                expected_f = reference["forces"].detach().numpy()
                expected_v = reference["virial"].detach().numpy().reshape(3,3).T
                actual_e, actual_f = data[:,6], data[:,3:6]
                actual_v = data[:,7:16].sum(axis=0).reshape(3,3)
                if native is not None:
                    native.update(energy=actual_e, force=actual_f, virial=actual_v)
                for key, actual, expected in (("energy",actual_e,expected_e),
                                               ("force",actual_f,expected_f),
                                               ("virial",actual_v,expected_v)):
                    errors[key] = max(errors[key], float(np.max(np.abs(actual-expected))))
                    rtol, atol = tolerances[key]
                    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol,
                                               err_msg=f"{name} {key} step {step}")
            (path / "errors.json").write_text(json.dumps(errors, indent=2)+"\n")
            return errors

    def check_smooth_message_cutoff(self, **options):
        # A saturated center, sparse pairs on both sides of the message
        # cutoff (inside the radial cutoff), and an isolated atom.
        atoms = Atoms("FeC" * 5, positions=[
            [3., 3., 3.], [4.1, 3., 3.], [3., 4.2, 3.],
            [3., 10., 3.], [5.25, 10., 3.],
            [3., 17., 3.], [5.99, 17., 3.],
            [3., 24., 3.], [6.1, 24., 3.], [15., 15., 15.],
        ], cell=[32., 32., 32.], pbc=True)
        for mode in ("scalar-state-messages", "angular-state-messages"):
            with self.subTest(mode=mode):
                model = model_for(mode, smooth_message_cutoff=True,
                                  message_support_limit=0.5, message_cutoff=3.0)
                self.run_model(model, atoms, mode+"-smooth", **options)

    @staticmethod
    def small_atoms():
        return Atoms("FeCFeC", scaled_positions=[[.10,.13,.22],[.82,.21,.37],
                      [.30,.75,.19],[.68,.63,.81]],
                     cell=[[4.1,.1,.2],[.0,4.3,.1],[.1,.0,4.5]], pbc=True)


@unittest.skipUnless(os.environ.get("RUNE_GPUMD_BINARY"), "RUNE_GPUMD_BINARY is not configured")
class NativeGPUMDTests(GPUMDRuns, unittest.TestCase):
    def test_smooth_message_cutoff(self):
        self.check_smooth_message_cutoff()

    def test_invalid_smoothing_metadata(self):
        model = model_for("angular-state-messages", smooth_message_cutoff=True)
        for field, value in (("smooth_message_cutoff", 2), ("message_support_limit", 0)):
            with self.subTest(field=field):
                output = self.run_model(
                    model, self.small_atoms(), f"invalid-{field}", expect_failure=True,
                    edit_model_text=lambda text: text.replace(f"\n{field} 1\n", f"\n{field} {value}\n"),
                )
                self.assertIn(field, output)

    def test_cached_neighbor_rebuilds_and_geometry_frames(self):
        # Direct frames cover cell/PBC/type changes that fixed-cell NVE cannot.
        source = Path(os.environ["RUNE_GPUMD_BINARY"]).resolve().parent
        nvcc = shutil.which("nvcc")
        objects = sorted((source / "force/mobius").glob("*.o"))
        objects += [source / p for p in ("force/neighbor.o", "force/potential.o", "model/box.o")]
        if not nvcc or len(objects) != 9 or not all(p.exists() for p in objects):
            self.skipTest("Neighbor harness requires nvcc and the matching GPUMD build objects")
        architecture = os.environ.get("RUNE_GPUMD_TEST_CUDA_ARCH")
        if not architecture:
            if not torch.cuda.is_available():
                self.skipTest("Set RUNE_GPUMD_TEST_CUDA_ARCH with CPU-only PyTorch")
            major, minor = torch.cuda.get_device_capability()
            architecture = f"sm_{major}{minor}"
        repository = Path(__file__).resolve().parents[1]
        with run_directory("neighbor-cache") as path:
            binary = path / "neighbor-check"
            command = [nvcc, "-std=c++14", "-O3", f"-arch={architecture}", "-I", str(source),
                       str(repository / "tests/native/mobius_neighbor.cu"),
                       *map(str, objects), "-lcublas", "-o", str(binary)]
            build = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, timeout=120)
            (path / "build.log").write_text(build.stdout)
            self.assertEqual(build.returncode, 0, build.stdout)
            check = subprocess.run([sys.executable, str(repository / "tests/mobius_neighbor_check.py"),
                                    "--repo", str(repository), "--binary", str(binary),
                                    "--output", str(path / "frames")],
                                   text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   timeout=180)
            (path / "check.log").write_text(check.stdout)
            self.assertEqual(check.returncode, 0, check.stdout)

    def test_modes_triclinic_periodic_images(self):
        for mode in ARCHITECTURES:
            with self.subTest(mode=mode):
                self.run_model(model_for(mode), self.small_atoms(), mode+"-small")

    def test_published_models(self):
        models = Path(__file__).resolve().parents[1] / "models"
        for name in PUBLISHED_MODELS:
            with self.subTest(model=name):
                model = load_model(models / name / "model.pt", device="cpu")
                self.run_model(model.double().eval(), self.small_atoms(), name, steps=3)

    def test_modes_large_cell_gpu_bins(self):
        atoms = Atoms("FeCFeCFeC", positions=[[.2,.3,.4],[19.2,.6,.4],[2.,1.,.7],
                      [8.,7.,9.],[9.8,7.2,8.1],[14.,14.,14.]],
                      cell=[[20.,.2,.4],[0.,20.5,.3],[.2,0.,21.]], pbc=True)
        for mode in ARCHITECTURES:
            with self.subTest(mode=mode):
                self.run_model(model_for(mode), atoms, mode+"-large")

    def test_empty_edges_and_runtime_model_dimensions(self):
        atoms = Atoms("FeC", positions=[[2.,2.,2.],[12.,12.,12.]], cell=[30.,30.,30.], pbc=True)
        for mode in ARCHITECTURES:
            with self.subTest(mode=mode):
                model = model_for(mode, hidden_dim=16, ffn_dim=24, message_dim=12,
                                  blocks=2, activation="tanh")
                self.run_model(model, atoms, mode+"-empty")

    def test_angular_cutoff_above_radial_and_zbl(self):
        for mode in ("angular-state-messages", "local-angular"):
            with self.subTest(mode=mode):
                model = model_for(mode, rcut_radial=3., rcut_angular=4.2,
                                  zbl=[.8,2.8], state_l_max=2)
                self.run_model(model, self.small_atoms(), mode+"-angular-zbl")

    def test_first_order_angular_state_messages(self):
        model = model_for("angular-state-messages", state_l_max=1, rcut_radial=3., rcut_angular=4.2)
        self.run_model(model, self.small_atoms(), "first-order-angular-messages")

    def test_rejects_invalid_model_metadata(self):
        model = model_for("angular-state-messages")
        for name, field, replacement, error in (
            ("section", "ints", "invalid", "expected 'ints'"),
            ("integer", "state_l_max", "unknown_field", "unsupported integer field: unknown_field"),
            ("real", "norm_eps", "unknown_field", "unsupported real field: unknown_field"),
        ):
            with self.subTest(name=name):
                output = self.run_model(
                    model, self.small_atoms(), f"invalid-{name}", expect_failure=True,
                    edit_model_text=lambda text: text.replace(f"\n{field} ", f"\n{replacement} ", 1),
                )
                self.assertIn(error, output)

    def test_short_nve_matches_reference_each_step(self):
        for mode in ARCHITECTURES:
            with self.subTest(mode=mode):
                self.run_model(model_for(mode), self.small_atoms(), mode+"-nve", steps=10)

    def test_non_warp_aligned_network_channels(self):
        for mode in ARCHITECTURES:
            with self.subTest(mode=mode):
                self.run_model(model_for(mode, hidden_dim=36, ffn_dim=53,
                    message_dim=15, message_groups=3, blocks=2),
                    self.small_atoms(), mode+"-warp-tail")

    def test_descriptor_derivatives_across_angular_orders(self):
        for order in (1, 2, 4, 6, 8):
            with self.subTest(order=order):
                model = model_for("angular-state-messages", l_max=order,
                    state_l_max=order,
                    l_max_4body=2 if order >= 2 else 0,
                    has_q_112=int(order >= 2), has_q_123=int(order >= 3),
                    has_q_233=int(order >= 3), has_q_134=int(order >= 4))
                self.run_model(model, self.small_atoms(), f"derivative-order-{order}")

    def test_radial_channels_and_basis_group_boundaries(self):
        # Exercise partial subwarps, multiple channels per lane, and long basis
        # recurrences in the same FP64 energy/force/virial reference check.
        for channels in (2, 3, 5, 17, 33):
            with self.subTest(channels=channels):
                model = model_for("local-invariant", n_max_radial=channels-1,
                    n_max_angular=channels-1, basis_size_radial=20,
                    basis_size_angular=18)
                self.run_model(model, self.small_atoms(), f"radial-channels-{channels}")

    def test_neighbors_enter_cutoff_within_skin_displacement(self):
        # The pair starts outside the true cutoff but inside the skin. Each
        # atom moves only ~0.3 A, so a 1 A candidate skin remains reusable
        # while radial/message edges must change from absent to present.
        atoms = Atoms("FeC", positions=[[15.,15.,15.], [19.2,15.,15.]],
                      cell=[40.,40.,40.], pbc=True)
        for mode in ARCHITECTURES:
            with self.subTest(mode=mode):
                model = model_for(mode)
                frames = []
                self.run_model(model, atoms, mode+"-cutoff-within-skin", steps=60,
                    velocities=[[.5,0.,0.],[-.5,0.,0.]], time_step=.01, frames=frames)
                counts = [len(neighbor_list("i", frame, model.params["rcut_radial"]))
                          for frame in [atoms, *frames]]
                self.assertEqual(counts[0], 0)
                self.assertEqual(counts[-1], 2)

    def test_workspace_reuse_with_changing_and_empty_neighbors(self):
        # A fast atom passes two separated atoms, then leaves both cutoffs.
        # This exercises 0 -> 2 -> 4 -> 2 -> 0 directed edges in one evaluator;
        # retained accumulators must not leak into later, isolated configurations.
        # The imposed velocity is a numerical regression, not a physical MD setup.
        atoms = Atoms("FeCFe", positions=[[15.,15.,15.], [20.,15.,15.], [25.,16.3,15.]],
                      cell=[40.,40.,40.], pbc=True)
        velocities = [[0.,0.,0.], [0.,0.,0.], [-30.,0.,0.]]
        for mode in ARCHITECTURES:
            with self.subTest(mode=mode):
                model = model_for(mode, blocks=2)
                frames = []
                self.run_model(model, atoms, mode+"-workspace-reuse", steps=48,
                               velocities=velocities, time_step=.01, frames=frames)
                counts = {}
                for name in ("radial", "angular"):
                    counts[name] = [len(neighbor_list("i", frame, model.params[f"rcut_{name}"]))
                                    for frame in [atoms, *frames]]
                    self.assertEqual(counts[name][0], 0)
                    self.assertGreaterEqual(max(counts[name]), 4)
                    self.assertGreaterEqual(len(set(counts[name])), 3)
                    self.assertEqual(counts[name][-3:], [0, 0, 0])

    def test_mixed_pbc_and_additional_model_options(self):
        small = self.small_atoms()
        small.pbc = [True, False, True]
        self.run_model(model_for("local-invariant", activation="gelu"), small, "mixed-small-gelu")
        self.run_model(model_for("local-angular", activation="gelu"),
                       small, "mixed-local-equivariant-gelu")
        large = self.small_atoms()
        large.set_cell([[20.,.2,.4],[0.,20.5,.3],[.2,0.,21.]])
        large.pbc = [True, False, True]
        self.run_model(model_for("scalar-state-messages", angular_channels=0), large, "mixed-large-vector0")
        coefficients = [.18175,3.1998,.50986,.94229,.28022,.4029,.02817,.20162]
        zbl = dict(rc_inner=0., rc_outer=0., flexible=True,
                   parameters=[[.5,2.8,*coefficients]]*3)
        self.run_model(model_for("angular-state-messages", zbl=zbl), small, "flexible-zbl")

    def test_heat_current_is_rejected_outside_local_mode(self):
        for mode in ("scalar-state-messages", "angular-state-messages", "local-angular"):
            with self.subTest(mode=mode):
                output = self.run_model(model_for(mode), self.small_atoms(), mode+"-heat",
                    extra="compute_hnemd 1 0.001 0 0\n", expect_failure=True)
                self.assertIn("support heat-current/HNEMD", output)
        output = self.run_model(
            model_for("angular-state-messages"), self.small_atoms(), "angular-state-messages-compute-jp",
            extra="compute 1 1 jp\n", expect_failure=True,
        )
        self.assertIn("support heat-current/HNEMD",output)

    def test_neighbor_capacity_is_rejected(self):
        output = self.run_model(model_for("local-invariant",max_neighbors_radial=1),self.small_atoms(),
                                "neighbor-capacity",expect_failure=True)
        self.assertIn("neighbor capacity exceeded",output)

    def test_message_layers_require_message_weights(self):
        output = self.run_model(
            model_for("local-angular"), self.small_atoms(), "local-equivariant-layers",
            expect_failure=True,
            edit_model_text=lambda text: text.replace(
                "\nmessage_layers 0\n", "\nmessage_layers 1\n"
            ),
        )
        self.assertIn("missing or incorrectly shaped tensor 'message_blocks.0.", output)

    def test_local_model_rejects_message_weights(self):
        output = self.run_model(
            model_for("angular-state-messages"), self.small_atoms(), "unexpected-messages",
            expect_failure=True,
            edit_model_text=lambda text: text.replace("\nmessage_layers 2\n", "\nmessage_layers 0\n"),
        )
        self.assertIn("unexpected tensor 'message_blocks.0.", output)

    def test_trained_checkpoint_weights_and_runtime_dimensions(self):
        from test_mobius_local_equivariant import train_potential_checkpoint

        with run_directory("angular-state-message-training") as path:
            checkpoint = train_potential_checkpoint(
                path, message_layers=2, message_dim=11, message_groups=3, angular_channels=4,
            )
            model = load_model(checkpoint, device="cpu").double().eval()
            self.run_model(model, self.small_atoms(), "trained-angular-state-messages")

    def test_trained_local_equivariant_checkpoint(self):
        from test_mobius_local_equivariant import train_potential_checkpoint

        with run_directory("local-equivariant-training") as path:
            checkpoint = train_potential_checkpoint(path)
            model = load_model(checkpoint, device="cpu").double().eval()
            self.run_model(model, self.small_atoms(), "trained-local-equivariant")

    def test_positions_outside_multiple_periods(self):
        atoms=Atoms("FeCFeC",positions=[[1.,1.,1.],[64.7,1.,1.],[8.,8.,8.],[-55.8,8.,8.]],
                    cell=[20.9,20.9,20.9],pbc=True)
        self.run_model(model_for("angular-state-messages"), atoms, "unwrapped-large")

    def test_existing_gpumd_lj_potential_still_runs(self):
        upstream = Path(os.environ["RUNE_GPUMD_BINARY"]).resolve().parents[1]
        source = upstream / "potentials/lj/Ar_10A.txt"
        if not source.exists():
            self.skipTest("Official GPUMD Ar LJ fixture is absent")
        with run_directory("stock-lj") as path:
            shutil.copyfile(source,path/"lj.txt")
            atoms=Atoms("Ar4",positions=[[1.,1.,1.],[5.,1.,1.],[1.,5.,1.],[1.,1.,5.]],
                        cell=[30.,30.,30.],pbc=True)
            atoms.set_array("vel",np.zeros((4,3)))
            write(path/"model.xyz",atoms,format="extxyz")
            (path/"run.in").write_text("potential lj.txt\nensemble nve\ntime_step 0.001\n"
                "dump_xyz 1 native.xyz precision double force potential virial\nrun 5\n")
            result=subprocess.run([os.environ["RUNE_GPUMD_BINARY"]],cwd=path,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=120)
            (path/"gpumd.log").write_text(result.stdout)
            self.assertEqual(result.returncode,0,result.stdout)
            lines=(path/"native.xyz").read_text().splitlines()
            self.assertEqual(len(lines),30)
            for start in range(2,len(lines),6):
                values=np.array([[float(v) for v in line.split()[1:]] for line in lines[start:start+4]])
                self.assertTrue(np.isfinite(values).all())


@unittest.skipUnless(os.environ.get("RUNE_GPUMD_BINARY") and os.environ.get("RUNE_GPUMD_FP32_BINARY"),
                     "RUNE_GPUMD_BINARY and RUNE_GPUMD_FP32_BINARY are both required")
class NativeGPUMDFP32Tests(GPUMDRuns, unittest.TestCase):
    """A second GPUMD build of the same copy, configured with -DGPUMD_MOBIUS_FP32=ON.

    The harness does not configure or build GPUMD; point both variables at
    executables built from one installed copy, one per precision.
    """

    def test_smooth_message_cutoff_in_single_precision(self):
        self.check_smooth_message_cutoff(binary=os.environ["RUNE_GPUMD_FP32_BINARY"],
                                         tolerances=FP32_TOLERANCES, precision="single")

    def test_modes_match_reference_within_single_precision(self):
        for mode in ARCHITECTURES:
            with self.subTest(mode=mode):
                self.run_model(model_for(mode), self.small_atoms(), mode+"-fp32",
                               binary=os.environ["RUNE_GPUMD_FP32_BINARY"],
                               tolerances=FP32_TOLERANCES, precision="single")

    def test_published_models_in_single_precision(self):
        models = Path(__file__).resolve().parents[1] / "models"
        for name in PUBLISHED_MODELS:
            with self.subTest(model=name):
                model = load_model(models / name / "model.pt", device="cpu")
                self.run_model(model.double().eval(), self.small_atoms(), name+"-fp32", steps=3,
                               binary=os.environ["RUNE_GPUMD_FP32_BINARY"],
                               tolerances=FP32_TOLERANCES, precision="single")

    def test_published_message_models_near_cutoff(self):
        # Isolated pairs straddle the 6 Å cutoff. No other neighbors mask
        # the small message that enters the normalization at the inner pair.
        atoms = Atoms("Si4", positions=[[7., 3., 6.], [12.9999, 3., 6.],
                                        [7., 12., 6.], [13.0001, 12., 6.]],
                      cell=[22., 22., 22.], pbc=True)
        models = Path(__file__).resolve().parents[1] / "models"
        for name in ("mobius-oam-moon", "mobius-oam-titan"):
            with self.subTest(model=name):
                model = load_model(models / name / "model.pt", device="cpu").double().eval()
                self.run_model(model, atoms, name+"-fp32-cutoff", time_step=1.e-8,
                               binary=os.environ["RUNE_GPUMD_FP32_BINARY"],
                               tolerances=FP32_TOLERANCES, precision="single")

    def test_fp32_rejects_out_of_range_weights(self):
        model = model_for("local-invariant")
        with torch.no_grad():
            model.q_scaler.fill_(1.e40)
        output = self.run_model(model, self.small_atoms(), "fp32-overflow",
                                binary=os.environ["RUNE_GPUMD_FP32_BINARY"], expect_failure=True)
        self.assertIn("tensor value outside working precision range", output)

    def test_single_precision_build_differs_from_fp64_build(self):
        # A missing or ignored flag produces a bitwise-identical FP64 run, which
        # the reference tolerance alone cannot distinguish from a real FP32 run.
        for mode in ARCHITECTURES:
            with self.subTest(mode=mode):
                model = model_for(mode)
                fp64, fp32 = {}, {}
                self.run_model(model, self.small_atoms(), mode+"-compare-fp64", native=fp64)
                self.run_model(model, self.small_atoms(), mode+"-compare-fp32",
                               binary=os.environ["RUNE_GPUMD_FP32_BINARY"],
                               tolerances=FP32_TOLERANCES, native=fp32, precision="single")
                for key, (rtol, atol) in FP32_TOLERANCES.items():
                    delta = float(np.max(np.abs(fp32[key]-fp64[key])))
                    self.assertGreater(delta, 0.,
                        f"{mode} {key}: the FP32 build is bitwise identical to FP64")
                    np.testing.assert_allclose(fp32[key], fp64[key], rtol=rtol, atol=atol,
                                               err_msg=f"{mode} {key} FP32 build vs FP64 build")

    def test_angular_cutoff_above_radial_and_zbl_in_single_precision(self):
        model = model_for("angular-state-messages", rcut_radial=3., rcut_angular=4.2,
                          zbl=[.8, 2.8], state_l_max=2)
        self.run_model(model, self.small_atoms(), "fp32-angular-zbl",
                       binary=os.environ["RUNE_GPUMD_FP32_BINARY"],
                       tolerances=FP32_TOLERANCES, precision="single")


if __name__ == "__main__":
    unittest.main()
