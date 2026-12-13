# Möbius-OAM models

Earth, Mars and Moon use the current `rune.potential` interface. OAM denotes OMat24
pretraining followed by fine-tuning on sAlex and MPTrj.

| Model | Parameters | `state_l_max` | `message_layers` | GPUMD | Weights |
|---|---:|---:|---:|---|---|
| [Earth](mobius-earth/README.md) | 3,802,507 | 0 | 0 | schema 3 | [model.pt](mobius-earth/model.pt) |
| [Mars](mobius-mars/README.md) | 3,877,835 | 4 | 0 | schema 3 | [model.pt](mobius-mars/model.pt) |
| [Moon](mobius-moon/README.md) | 4,444,795 | 0 | 2 | schema 3 | [model.pt](mobius-moon/model.pt) |

All checkpoints contain FP32 parameters and buffers, the descriptor scaler,
the ordered [element list](#elements) and the resolved architecture. They
support inference and weights-only fine-tuning. Full training resume requires
the original optimizer and random state.

## Inference

Run this example in the repository root with [RUNE installed](../docs/installation.md).

```python
from ase.build import bulk
from rune.potential.plugin import build_calculator

atoms = bulk("Si", "diamond", a=5.43, cubic=True)
for name in ("earth", "mars", "moon"):
    atoms.calc = build_calculator(f"models/mobius-{name}/model.pt", device="cpu")
    print(name, atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress())
```

See [GPUMD deployment](../docs/deployment.md) to generate a separate
`mobius.txt` for each model.

## Checking predictions

On CPU, Earth and Mars matched `main` at `e03310e` on 512 OMat24 structures
and eight additional test structures. The comparison used identical state
tensors and equivalent architecture settings in the two plugins. Total and
atomic energies, forces, stress and virial matched element by element in
FP32 and when the state tensors were promoted to FP64 before loading.

Loading in FP32 and then calling `.double()` is a different precision path.
The older implementation retains rounded angular derivative coefficients.
This can give small differences in forces, stress and virial.

For Earth and Mars, the native GPUMD evaluator was checked on an A100 for
three NVE steps on a four-atom Fe–C cell and a 216-atom Si cell. At the saved
coordinates, the largest absolute differences from the FP64 Python reference
were 1.25 × 10⁻¹⁴ eV or less for atomic energy, 8.71 × 10⁻¹⁴ eV/Å or less
for force components and 2.30 × 10⁻¹³ eV or less for total virial components.
These checks measure agreement between implementations.

To run the Earth and Mars CPU regression checks, use
`python -m unittest discover -s tests -p test_published_models.py`.
With a Möbius-enabled GPUMD executable, set `RUNE_GPUMD_BINARY` to its absolute
path and run `python -m unittest discover -s tests -p test_mobius_gpumd.py -k published`.

For Moon, CPU predictions from the published weights matched those from the
full fine-tuning checkpoint loaded with RUNE `1fd3e91`. Energies, forces and
stresses agreed exactly on Si, SiO₂, Fe–C and NaCl in FP32 and after converting
the loaded models to FP64. The GPUMD text export matched the original file
byte for byte.

## Reusing the recipes

Copy the chosen model's `recipes/` directory to a fresh run directory.
Place `omat24.xyz`, `salex.xyz` and `mptrj.xyz` under `data/` beside `recipes/`,
or edit the paths. Start training in `recipes/pretrain` and fine-tuning in
`recipes/finetune`. The latter reads the sixth pretraining checkpoint. The
recipes use the current plugin and preserve the training schedules. See
[distributed training](../docs/training.md#distributed-execution) for launch commands.

The older Local, MP and EQ checkpoints, original recipes and benchmark
results are available on [main](https://github.com/Jonsnow-willow/Rune/tree/main/models)
with their corresponding `rune.mobius` implementation.

## Elements

All three models encode these 89 elements in the same order.

```text
H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar
K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr
Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe
Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf
Ta W Re Os Ir Pt Au Hg Tl Pb Bi Ac Th Pa U Np Pu
```

Encoding an element does not establish accuracy for every composition, phase
or thermodynamic condition containing it. No independent spin or charge state
is exposed by the models.
