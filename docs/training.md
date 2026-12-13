# Training and fine-tuning

[Documentation](README.md) · [Configuration](configuration.md)

RUNE fits Möbius models to energy, force and virial labels. A run directory contains one `rune.toml` and references to its data.
Run all commands below from the project root after
[setting up the environment](installation.md).

## Train on your data

Create a directory such as `runs/my-model` with `rune.toml` and your labeled data.
The [complete configuration](configuration.md#a-complete-run) can be
used as the starting input. Select the elements and numerical settings for
your system before training:

```bash
python -m rune.cli.run train runs/my-model
```

Add `--device cuda` to use a CUDA GPU instead of the configured device.
An existing run with checkpoints must be continued explicitly with `--resume`.
Running `python -m rune.cli.run` without a subcommand trains the current
directory using its `rune.toml`.

### Data conventions

The standard data input is extended XYZ. Energy is a total structure energy in
eV, forces are in eV/Å, and positions/cell vectors are in Å. Virial is a total
structure quantity in eV. When stress labels are supplied instead, they use ASE
units of eV/Å³ and are converted by `virial = -stress * volume`.

| Label | Shape or meaning |
| --- | --- |
| `energy` | Scalar total energy for a structure |
| `forces` | One three-component vector per atom |
| `virial` | Nine tensor entries or six components in ASE Voigt order |
| `stress` | Nine tensor entries or six components in ASE Voigt order |

The six-component order is `xx, yy, zz, yz, xz, xy`. Use consistent energy
references and stress signs across your sources. Forces are required when the
force-loss weight is nonzero. Omit `data.test_file` to train without a test
loader; an explicitly configured missing test file is an error. For data without
virial/stress labels, set `loss.virial = 0.0`.

`data_format = "auto"` selects eager or indexed extended-XYZ loading according
to file size. `eager` and `lazy_xyz` select those paths explicitly. Lazy indices
are stored under `data.index_dir`, which defaults to `.rune_index` in the run.

## Fine-tune a trained model

Start a new run from a current training checkpoint. For example, copy the
configuration that produced `runs/my-model/checkpoints/best.pt`:

```bash
mkdir -p runs/my-finetune
cp runs/my-model/rune.toml runs/my-finetune/rune.toml
```

Keep the same `[model]` section, including element order. Add a checkpoint
path relative to the new directory and update the existing `[data]` section
to point to the new labeled data. The example expects `train.xyz` in
`runs/my-finetune`.

```toml
[finetune]
checkpoint = "../my-model/checkpoints/best.pt"

[data]
train_file = "train.xyz"
batch_size = 5
```

Choose the learning rate, epochs and loss weights for this stage, then run

```bash
python -m rune.cli.run finetune runs/my-finetune
```

Fine-tuning loads all weights and the saved descriptor scaler, then creates a
new optimizer, scheduler, epoch count, best score, and random state using the
configured seed. It does not automatically freeze layers, refit energy
references, or choose new loss weights. Leave `runtime.resume_model_only` at
its default `false`; the fine-tuning entry selects weights-only initialization
when it starts a new stage.

## Mixed training data

`train_file` can be a list and `train_repeats` specifies a positive integer
number of presentations for each source. For example, in a run directory with
`alex.xyz` and `mptrj.xyz`:

```toml
[data]
train_file = ["alex.xyz", "mptrj.xyz"]
train_repeats = [1, 8]
data_format = "lazy_xyz"
batch_size = 16
num_workers = 4

[runtime]
gradient_accumulation_steps = 2
```

One mixed epoch presents each selected frame from the first source once and
from the second source eight times, shuffled together. Repeats reuse dataset
objects and indices without copying XYZ files. `frame_stride` and
`max_train_frames` apply separately to each source before repetition. The test
dataset remains a single unrepeated file. This example explains the sampling
mechanism; select source proportions for your own training objective.

## Training acceleration

Set `acceleration = "auto"` under `[runtime]` to select training kernels,
batch balancing and graph buckets for the current run. Use `"off"` for a
reference run. The [automatic training policy](configuration.md#automatic-training-acceleration)
describes the preflight checks and individual overrides. Compare total time
including startup and validation as well as warmed training steps. Inspect
`logs/acceleration.json` to check the actual decisions after starting or resuming.

## Distributed execution

Use `torchrun` to launch one process per GPU:

```bash
torchrun --nproc_per_node=2 -m rune.cli.run train runs/my-model --device cuda
torchrun --nproc_per_node=2 -m rune.cli.run finetune runs/my-finetune --device cuda
```

`data.batch_size` is per process. With eight GPUs, batch size 16 per process,
and accumulation 2, an ordinary optimizer update uses 256 structures. The final
update can be smaller; the distributed sampler can pad the shuffled dataset
prefix so each rank receives the same number of frames. Schedulers advance at
epoch boundaries.

Set `data.balance_batches = true` to balance distributed training by atom
count. Each rank reconstructs the same global batch from the sampler seed
and epoch, then assigns the largest structures first to ranks with space.
Each optimizer step keeps the same samples, including repeats and padding.
Assignments within the step can change and floating-point reductions can
differ. Evaluation and single-process sampling are unchanged. The cost
estimate uses frame metadata, so no extra neighbor lists or inter-rank
communication are needed for assignment. Edge counts can still vary at
fixed atom count.

To use [CUDA Graph buckets](configuration.md#cuda-graphs-on-one-or-more-gpus)
with DDP, set `runtime.cuda_graph_buckets` in the same configuration on
every rank, use one process per GPU and keep `gradient_accumulation_steps = 1`.
The same launch commands work for eager and graph training. The first time
a rank encounters a bucket it captures local computation only. PyTorch DDP
averages gradients before clipping and the optimizer step, including when
other ranks run an eager batch. Set `runtime.cuda_graph_buckets = "auto"`
to calibrate on the selected sampler's per-rank batch distribution.

## Continue a run

```bash
python -m rune.cli.run finetune runs/my-finetune --resume checkpoints/last.pt --epochs 2
python -m rune.cli.run train runs/my-model --resume checkpoints/last.pt --epochs 100
```

`--epochs` is the total target, not the number of additional epochs. `--resume`
(or `runtime.resume`) takes precedence over `finetune.checkpoint` and restores
the model, optimizer, scheduler, completed epoch, best score, and RNG state.
Strict continuation rejects incompatible plugin, model-parameter, and scheduler
settings. Checkpoints are saved at epoch boundaries; unfinished-epoch recovery
is not supported.

To inspect a checkpoint without loading the run configuration:

```bash
python -m rune.cli.run report runs/my-finetune --checkpoint checkpoints/last.pt
```

## Outputs and checkpoint retention

A run writes:

```text
runs/my-finetune/
├── rune.toml
├── checkpoints/
│   ├── best.pt
│   └── last.pt
├── exports/
│   └── mobius.txt
└── logs/
    └── metrics.csv
```

Full checkpoints contain the plugin identity, resolved model parameters, run
configuration, model/optimizer/scheduler states, epoch metrics, best score,
and RNG state. To retain historical checkpoints as well:

```toml
[runtime]
save_every = 1
keep_every = 5
```

`keep_every` defaults to `0` (disabled). A value of 5 retains
`epoch-0005.pt`, `epoch-0010.pt`, and so on, plus the final epoch on normal
completion. For 13 epochs, this keeps epochs 5, 10, and 13. The interval uses the
cumulative epoch number after resuming. These full-state checkpoints can also
be selected with `--resume`.

Historical checkpoints are not overwritten or automatically deleted. Branching
from an earlier checkpoint into a run with a colliding history requires a new
run directory. `save_every` controls updates of `last.pt`; zero disables periodic
updates, but normal completion still writes `last.pt`. `best.pt` tracks the best
score. Checkpoints are published atomically, so a failed write does not replace
the previous complete checkpoint.

Training writes `exports/mobius.txt` at completion. Set `runtime.export_every`
to enable periodic exports. See [deployment](deployment.md) to use the file in GPUMD.
