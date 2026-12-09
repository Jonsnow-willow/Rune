# Möbius-OAM models

Three trained Möbius models are included in this repository. Each directory
contains a `model.pt` weight, a model card, and two training configurations.
OAM denotes OMat24 pretraining followed by fine-tuning on sAlex and MPTrj.

| Model | Parameters | Pretraining completed / planned | Matbench CPS |
|---|---:|---|---:|
| [mobius-oam-loc](mobius-oam-loc/README.md) | 2,977,803 | 6  cosine epochs | 0.680395 |
| [mobius-oam-mp](mobius-oam-mp/README.md) | 3,327,499 | 6  cosine epochs | 0.772360 |
| [mobius-oam-eq](mobius-oam-eq/README.md) | 5,001,403 | 6  cosine epochs | 0.840992 |

All three completed one mixed fine-tuning epoch with sAlex once and MPTrj
eight times. Here MP means message passing; it is distinct from the MPTrj
dataset and from the separately trained MPTrj model.

Local uses local many-body invariant descriptors and a shared scalar network.
MP adds grouped scalar messages and contracts transient directional aggregates
within each block. EQ carries angular directional state between message blocks.
The models differ in capacity and training schedule; their results do not isolate
an architectural effect. See the [architecture documentation](../docs/architecture.md).

## Archive status

These weights and their TOML recipes use the historical format. The Local and
MP checkpoints require migration for use with `rune.potential`. The archived
EQ model uses a retired message kernel. Its metrics describe that model alone.
For results from a current training run, use the [inference guide](../docs/inference.md)
or the [native deployment guide](../docs/deployment.md).

## Elements

All three encode these 89 elements, in this order:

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
