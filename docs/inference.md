# Inference

[Documentation](README.md) · [Model cards](../models/README.md)

Use a checkpoint from a run with `plugin = "rune.potential"`. All four
architectures support the same ASE interface. The example assumes a model
trained on silicon and a run directory of `runs/my-model`.
See [training](training.md) to produce the checkpoint.

## ASE energy, forces, and stress

```python
from ase.build import bulk
from rune.potential.plugin import build_calculator

atoms = bulk("Si", "diamond", a=5.43, cubic=True)
atoms.calc = build_calculator("runs/my-model/checkpoints/best.pt", device="cpu")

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
    "runs/water/checkpoints/best.pt", device="cpu", compute_stress=False,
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

## Loading a model directly

```python
from rune.potential.plugin import load_model

model = load_model("runs/my-model/checkpoints/best.pt", device="cpu")
print(model.params)
```

Use the Calculator for ordinary ASE structures. A direct model call expects a
RUNE tensor batch; the model-owned `rune.potential.interface.batch.BatchBuilder`
constructs it when lower-level integration is needed. The root `rune` package
exposes package metadata; model capabilities live in their explicit modules.

A current training checkpoint also contains the state needed to resume the run.
Use a checkpoint from a trusted source. The exported `mobius.txt` is an input to
the [native GPUMD evaluator](deployment.md).
