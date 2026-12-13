<p align="center">
  <img src="docs/assets/rune-logo.png" alt="RUNE logo" width="600">
</p>

# RUNE

RUNE trains, fine-tunes, and deploys machine-learned interatomic potentials.
It fits Möbius potentials to energies, forces and virials, predicts with ASE,
and exports a native CUDA evaluator for GPUMD.

Two settings control the Möbius architecture. `state_l_max` sets the highest
angular order retained at each atom, with zero selecting scalar states.
`message_layers` sets how many times atoms exchange hidden features, with zero
selecting a local model.
[Möbius configuration](docs/configuration.md#möbius-architectures)

## Setup

Use Python 3.10 or newer and run the commands and Python examples below from
the repository root. Create an environment and install RUNE:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
rune --help
```

For development, use `python -m pip install -e .`. The equivalent module CLI is
`python -m rune.cli.run`; with the dependencies installed, it also runs directly
from this source checkout.
See [environment setup](docs/installation.md) for Windows and CUDA details.

## Möbius-OAM models

[Earth](models/mobius-earth/README.md), [Mars](models/mobius-mars/README.md)
and [Moon](models/mobius-moon/README.md) cover 89 elements.
The [model catalog](models/README.md) compares their architectures,
Matbench Discovery scores and GPUMD support, and links to weights and recipes.

## Use a trained model

This example evaluates a silicon cell with Earth. To try Mars or Moon,
change the model directory to `mobius-mars` or `mobius-moon`.

```python
from ase.build import bulk
from rune.potential.plugin import build_calculator

atoms = bulk("Si", "diamond", a=5.43, cubic=True)
atoms.calc = build_calculator("models/mobius-earth/model.pt", device="cpu")

print("Energy (eV):", atoms.get_potential_energy())
print("Forces (eV/Å):", atoms.get_forces())
print("Stress (eV/Å³):", atoms.get_stress(voigt=False))
```

Use your own structure with `ase.io.read`. Stress requires a cell with positive
volume. The [inference guide](docs/inference.md) covers molecules and GPU
prediction. For trajectories, see
[neighbor reuse and CUDA Graph replay](docs/inference.md#repeated-ase-calculations).

## Train and fine-tune

A run is a directory containing `rune.toml` and references to labeled data.
Prepare a configuration and your own labeled data using the
[training guide](docs/training.md), then start or continue a run:

```bash
python -m rune.cli.run train runs/my-model
python -m rune.cli.run train runs/my-model --resume checkpoints/last.pt --epochs 100
```

To initialize a new optimization stage, copy the current training configuration
to a fresh run directory, set `finetune.checkpoint` to the source checkpoint
and update the data paths.

```bash
python -m rune.cli.run finetune runs/my-finetune
```

See the [fine-tuning guide](docs/training.md#fine-tune-a-trained-model) for
the run layout and checkpoint path.

## Deploy in GPUMD

All four Möbius architectures use the same `mobius.txt` format and GPUMD
executable. Export a [published model](models/README.md) or a training checkpoint.

```python
from rune.potential.plugin import load_model, export_model

model = load_model("models/mobius-earth/model.pt", device="cpu")
export_model(model, "runs/gpumd/mobius.txt")
```

Install the adapter in a clean GPUMD checkout, build it for your GPU and
set `potential mobius.txt` in `run.in`. The [deployment guide](docs/deployment.md)
covers the FP64 CUDA build and the checks for Earth, Mars and Moon.

## Authors:

| Name                  | contact                           |
| --------------------- | --------------------------------- |
| Jiahui Liu            | liujiahui@zgci.ac.cn              |

## Documentation and report

| Topic | Entry |
| --- | --- |
| Environment and prediction | [Setup](docs/installation.md) · [Inference](docs/inference.md) |
| Training and `rune.toml` | [Training](docs/training.md) · [Configuration](docs/configuration.md) |
| Export and GPUMD compilation | [Deployment](docs/deployment.md) |
| Model architecture | [Architecture](docs/architecture.md) |
| Trained weights and results | [Models](models/README.md) |
| Paper, validation, and benchmarks | [Paper](docs/paper.pdf) |
| Full guide | [Documentation](docs/README.md) |
