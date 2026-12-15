# Möbius-OAM models

Earth, Mars, Moon and Titan predict energies, forces and stresses for systems
containing any of the [89 supported elements](#elements). Each model includes
FP32 weights for ASE inference, fine-tuning and [GPUMD export](../docs/deployment.md).

| Model | Architecture | Parameters | GPUMD heat current | Weights |
|---|---|---:|:---:|---|
| [Earth](mobius-oam-earth/README.md) | Local invariant descriptors | 3,802,507 | Yes | [model.pt](mobius-oam-earth/model.pt) |
| [Mars](mobius-oam-mars/README.md) | Local angular states up to order 4 | 3,877,835 | No | [model.pt](mobius-oam-mars/model.pt) |
| [Moon](mobius-oam-moon/README.md) | Two message layers with transient vectors | 4,444,795 | No | [model.pt](mobius-oam-moon/model.pt) |
| [Titan](mobius-oam-titan/README.md) | Two message layers with angular states up to order 4 | 4,764,283 | No | [model.pt](mobius-oam-titan/model.pt) |

## Matbench Discovery

Titan achieved the highest combined performance score (CPS) of the four models.

| Model | CPS ↑ | F1 ↑ | RMSD AUC ↑ | κ SRME ↓ |
|---|---:|---:|---:|---:|
| Earth | 0.725397 | 0.752755 | 0.683074 | 0.596442 |
| Mars | 0.714310 | 0.752809 | 0.683204 | 0.652078 |
| Moon | 0.821841 | 0.850316 | 0.738903 | 0.386036 |
| Titan | 0.844791 | 0.864190 | 0.756796 | 0.314920 |

We evaluated 256,963 WBM structures against the 2026-11-19 MP2020 reference.
F1 covers 215,488 unique prototypes. RMSD AUC uses a threshold of 0.05.
For κ SRME, we used finite displacements to predict thermal conductivity
at 300 K for 103 PhononDB-PBE materials. Unstable phonons incur a penalty.

`CPS = 0.5 × F1 + 0.4 × (1 − κ SRME / 2) + 0.1 × RMSD AUC`

## Inference

Run this example from the repository root with [RUNE installed](../docs/installation.md).

```python
from ase.build import bulk
from rune.potential.plugin import build_calculator

atoms = bulk("Si", "diamond", a=5.43, cubic=True)
for name in ("earth", "mars", "moon", "titan"):
    atoms.calc = build_calculator(f"models/mobius-oam-{name}/model.pt", device="cpu")
    print(name, atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress())
```

See [ASE inference](../docs/inference.md) for GPU and trajectory examples.

## Training recipes

All four models used six epochs of OMat24 pretraining followed by one
fine-tuning epoch with one pass over sAlex and eight passes over MPTrj.
Both stages used a global batch size of 256 structures.

Each model card links to both recipes. The supplied `model.pt` can initialize
a [new fine-tuning run](../docs/training.md#fine-tune-a-trained-model).
Resuming a run requires its full training checkpoint.

## Elements

```text
H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar
K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr
Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe
Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf
Ta W Re Os Ir Pt Au Hg Tl Pb Bi Ac Th Pa U Np Pu
```

Validate the model for your composition, phase and operating conditions.
The models have no separate inputs for spin or charge.
