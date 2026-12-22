# RUNE documentation

RUNE trains and fine-tunes interatomic potentials and uses them through ASE or
GPUMD. The guides below cover the Python interface, Möbius architectures,
and training configurations. Commands are written for the project root.

| Task | Guide |
| --- | --- |
| Install RUNE and choose CPU or CUDA | [Installation](installation.md) |
| Predict energies, forces, and stress | [Inference](inference.md) |
| Train, fine-tune, and continue a run | [Training](training.md) |
| Configure a Möbius run in `rune.toml` | [Configuration](configuration.md) |
| Export a potential and run it in GPUMD | [Deployment](deployment.md) |
| Compare FP32 throughput and memory use | [GPUMD benchmarks](gpumd-benchmarks.md) |
| Understand the software and four Möbius architectures | [Architecture](architecture.md) |

The [model catalog](../models/README.md) compares Earth, Mars, Moon and Titan
and links to their weights and training recipes.
The [deployment guide](deployment.md) explains how to export native text potentials.
Use the [ASE interface](inference.md) for prediction and the
[training guide](training.md) to prepare runs with your own labeled data.

The [technical report](paper.pdf) describes the software, model family,
training routes, validation, and benchmark results.

## Package organization

```text
rune/
├── cli/        configuration, arguments, and dispatch
├── runtime/    devices, distributed execution, checkpoints, and logging
├── datasets/   structures, labels, neighbors, and batches
├── training/   training and fine-tuning entry points and shared trainer
└── potential/  Möbius model, derivatives, serialization, ASE and GPUMD interfaces
```

A run follows `rune.toml` → model plugin → constructed model → shared trainer.
Each model folder owns its mathematical operations and external interfaces.
[The plugin contract](configuration.md#model-plugin-interface) explains how to
add a model without adding model-name switches to the shared training code.
