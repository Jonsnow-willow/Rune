# Inference

[Documentation](README.md) · [Model cards](../models/README.md)

Use the bundled [Earth, Mars, Moon or Titan weights](../models/README.md) or a
checkpoint from a [training run](training.md) with `plugin = "rune.potential"`.
All four architectures support the same ASE interface. Run these examples
from the repository root.

## ASE energy, forces, and stress

```python
from ase.build import bulk
from rune.potential.plugin import build_calculator

atoms = bulk("Si", "diamond", a=5.43, cubic=True)
atoms.calc = build_calculator("models/mobius-oam-earth/model.pt", device="cpu")

energy = atoms.get_potential_energy()
forces = atoms.get_forces()
stress = atoms.get_stress(voigt=False)

print("Energy (eV):", energy)
print("Forces (eV/Å):", forces)
print("Stress (eV/Å³):", stress)
```

Use `ase.io.read` to load a structure from disk. The checkpoint must include all
elements in the structure.

`get_stress()` returns ASE's six-component Voigt representation by default;
`voigt=False` returns a 3 × 3 tensor. RUNE's model output is a total virial, and
the Calculator converts it to stress as `-virial / cell_volume`. Stress requires
a cell with positive volume. For a molecule without a cell, disable stress. This example uses a model trained on H and O.

```python
from ase.build import molecule
from rune.potential.plugin import build_calculator

atoms = molecule("H2O")
atoms.calc = build_calculator(
    "models/mobius-oam-earth/model.pt", device="cpu", compute_stress=False,
)
print(atoms.get_potential_energy())
print(atoms.get_forces())
```

The molecule example demonstrates the interface; it is not evidence of model
accuracy for molecular chemistry. The model's encoded elements and aggregate
benchmark results do not establish accuracy for every composition or condition.

For GPU prediction, use `device="cuda"` with a CUDA-enabled PyTorch environment.
The loader preserves the stored tensor precision. Unsupported elements raise
an error rather than being silently mapped to another element.

## Repeated ASE calculations

Keep one calculator attached as the atoms move. A force or stress query also
caches the energy, free energy, forces and, when enabled with a valid cell,
stress for the current geometry. For energy alone the default path skips
force differentiation. If you need all three properties, asking for forces
first avoids a separate energy pass. Alternatively, set
`prefetch_forces=True` to compute the derivatives even on an energy request.

For molecular dynamics or relaxation on a supported NVIDIA GPU, start with:

```python
from ase.build import bulk
from rune.potential.plugin import build_calculator

atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((2, 2, 2))
atoms.calc = build_calculator(
    "models/mobius-oam-mars/model.pt",
    device="cuda",
    skin=0.3,
    prefetch_forces=True,
    cuda_graph=True,
    triton=True,
)
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
stress = atoms.get_stress()
```

All four options are independent. For fixed-cell trajectories that never need
stress, set `compute_stress=False`. Keep stress enabled for a cell filter or
barostat. CPU users can enable the skin and force prefetch options.

- **Neighbor reuse.** A positive `skin` in ångströms extends the candidate
  radius. The calculator reapplies the exact radial and angular cutoffs on
  every evaluation. It rebuilds when any atom moves at least half the skin
  from the build positions, or when the cell, periodicity, elements or atom
  count change. Small fully periodic cells use direct image enumeration
  within a bounded pair count. Other systems use ASE's cell list. The
  default `skin=0.0` preserves ASE neighbor order and only reuses a list
  for identical geometry.
- **Graph replay.** `cuda_graph=True` captures up to two graphs per
  calculator. Replays update coordinates, species and periodic edges.
  Each graph accepts a fixed atom count, derivative mode and bounded edge
  counts. Shapes that do not fit after both slots are occupied, and frames
  with an empty neighbor list, use ordinary PyTorch execution. Call
  `atoms.calc.reset()` to release cached graphs and neighbors before a
  different workload. For a stream of unrelated system sizes, leave
  graph replay off.
- **Triton.** `triton=True` enables the supported message and descriptor
  kernels on NVIDIA SM80 or newer with Triton installed, FP32 or FP64 model
  weights and deterministic algorithms disabled. Unsupported model
  components retain their PyTorch implementation. It is independent of
  the training configuration. Both graph capture and Triton compilation
  add startup time. For short or one-off calculations, start with the
  default `cuda_graph=False` and `triton=False`.
  Inspect `calculator.triton_plan` to see the selected inference paths.
  Training and ASE use the same [message kernels](configuration.md#triton-message-fusion)
  and width fallbacks. Only training uses the fused SiLU second derivative
  and RMS normalization.

The optimized paths keep the checkpoint precision. Neighbor ordering and
parallel reductions can change floating-point rounding. Reuse the calculator
with a fixed model and device. Time changing geometries after warm-up to
measure inference, since ASE returns cached properties for an unchanged frame.

## Loading a model directly

```python
from rune.potential.plugin import load_model

model = load_model("models/mobius-oam-mars/model.pt", device="cpu")
print(model.params)
```

Use the Calculator for ordinary ASE structures. A direct model call expects a
RUNE tensor batch; the model-owned `rune.potential.interface.batch.BatchBuilder`
constructs it when lower-level integration is needed. Its `build` method returns
the dense layout by default. Pass `packed=True` for directed edge lists.
The root `rune` package exposes package metadata. Model capabilities live in
their explicit modules.

A current training checkpoint also contains the state needed to resume the run.
Use a checkpoint from a trusted source. The exported `mobius.txt` is an input to
the [native GPUMD evaluator](deployment.md).
