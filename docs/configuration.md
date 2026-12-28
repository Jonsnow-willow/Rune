# Configuration reference

[Documentation](README.md) · [Training guide](training.md)

All commands are run from the project root. Dataset and checkpoint paths inside
`rune.toml` are resolved relative to that run directory unless absolute.
Unknown section names, common fields, and model parameters are rejected.

## A complete run

Each run is a directory containing one `rune.toml` and its datasets:

```text
my-run/
├── rune.toml
├── train.xyz
└── test.xyz       # optional
```

This example trains a silicon–oxygen potential with second-order angular
states and two message layers. Adjust the element list and cutoffs for your data.

```toml
[model]
plugin = "rune.potential"

[model.params]
elements = ["Si", "O"]
rcut_radial = 5.0
rcut_angular = 4.0
n_max_radial = 4
n_max_angular = 4
basis_size_radial = 8
basis_size_angular = 8
l_max = 4
max_neighbors_radial = 100
max_neighbors_angular = 30
state_l_max = 2
message_layers = 2
angular_channels = 8

[data]
train_file = "train.xyz"
# test_file = "test.xyz"
batch_size = 5

[optimizer]
name = "adamw"
epochs = 500
learning_rate = 1.0e-3

[scheduler]
name = "none"

[loss]
energy = 1.0
forces = 1.0
virial = 0.1

[runtime]
device = "auto"
```

## Möbius architectures

Set `state_l_max` and `message_layers` in `[model.params]`. All configurations
use the local invariant descriptor, scalar encoder and atomic energy head.

| `state_l_max` | `message_layers` | Computation after the scalar encoder |
| ---: | ---: | --- |
| 0 | 0 | Read the atomic energy directly from the scalar state. |
| Positive | 0 | Project each atom's angular moments and update its scalar state from their squared norms. |
| 0 | Positive | Exchange grouped scalar messages. Each layer also contracts its transient vectors when `angular_channels > 0`. |
| Positive | Positive | Start with the local angular update. Each layer exchanges scalar messages, transports angular states and injects edge harmonics at every retained order. |

`state_l_max` is bounded by the descriptor's `l_max`. Setting it to zero
preserves the descriptor's local angular invariants. For positive orders,
`angular_channels` gives the number of channels per order and must be
positive. For scalar states with message layers, it sets the transient vector
width and can be zero. The default is 8.

`message_dim` sets the width of the local angular update and of the message
blocks when enabled. With positive `message_layers`, configure the edge
embedding and scalar messages using `message_groups`, `pair_dim`,
`message_basis_size` and `message_cutoff`. Checkpoints and native exports
store these settings with the weights.

The current angular-state message kernel requires weights trained with
per-order harmonic injection. The archived Möbius-OAM EQ checkpoint and
checkpoints trained with the earlier Cartesian first-order injection use
different kernels.

### Optional smoothing after message normalization

For models with positive `message_layers`, add these settings to
`[model.params]` when training a new model.

```toml
smooth_message_cutoff = true  # default false
message_support_limit = 1.0   # positive, in squared cutoff weights
```

With few neighbors, RMS normalization can cancel the decay of the aggregated
scalar message until very close to the cutoff. This can produce a large
force just inside the cutoff even when the force vanishes at the boundary.
In each layer, let `c_ij` be the existing cosine cutoff weight and set
`t_i = min(sum_j(c_ij²) / message_support_limit, 1)`. Multiply the normalized
scalar message by `1 - (1 - t_i)³` before the scalar update. The multiplier
and its first two derivatives match the constant branch at saturation.
Vector and angular messages keep their original edge weights.

The multiplier can also affect intermediate distances in sparse environments.
Train and validate with the intended setting, including checks of dissociation
curves. Checkpoints and [GPUMD exports](deployment.md) preserve the setting.
Existing models keep their original behavior.

## Shared sections and defaults

The model plugin resolves `[model.params]`. The following common settings are
handled by the training workflow. Omitted settings use the listed defaults.

| Section | Settings and defaults |
| --- | --- |
| `data` | `train_file = "train.xyz"`, optional `test_file`, `batch_size = 5`, `num_workers = 0`, `shuffle = true` |
| `data` loading | `data_format = "auto"` (`eager` and `lazy_xyz` also supported), `lazy_threshold_mb = 512`, `frame_stride = 1`, optional `max_train_frames` / `max_test_frames` |
| `data` workers | `multiprocessing_context = "auto"`, `pin_memory = "auto"`, `persistent_workers = "auto"`, `prefetch_factor = 2` |
| `data` indexing | `index_dir = ".rune_index"`, `cache_index = true`, `mmap_xyz = false` |
| `optimizer` | AdamW: `epochs = 500`, `learning_rate = 0.001`, `weight_decay = 0.0001`, `beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8` |
| `loss` | `energy = 1.0`, `forces = 1.0`, `virial = 0.1` |
| `runtime` | `device = "auto"`, `seed = 42`, `gradient_accumulation_steps = 1`, optional `gradient_clip_norm` |
| `runtime` checkpoints | `save_every = 1`, `keep_every = 0`, `export_every = 0`; optional `resume` path |
| `runtime` initialization | `resume_model_only = false`, `resume_reset_best = false`, `compute_descriptor_scaler_once = true`, optional `descriptor_scaler_max_batches` |
| `runtime` logging | `progress_log_interval = 0` |
| `runtime` acceleration | optional `acceleration = "auto"` or `"off"`. Omission keeps the individual settings below. |
| `runtime` CUDA Graphs | `cuda_graph_buckets = []` (off) |
| `runtime` CUDA message fusion | `triton_messages = false` |
| `runtime` descriptor fusion and distributed graph overlap | `triton_descriptors = false`, `ddp_graph_overlap = false` |

`train_file` may be a list. `train_repeats` supplies one positive integer per
training source; omission means one copy of each. The test dataset is a single
file and is not repeated. See [mixed data](training.md#mixed-training-data).

### DataLoader workers

With `num_workers > 0`, `[data]` defaults to `multiprocessing_context = "auto"`.
Training and validation use `spawn` on CUDA and the Python default on CPU,
regardless of `runtime.acceleration`. With `num_workers = 0`, Rune starts no
workers and ignores the start method.

To select a method explicitly, set `multiprocessing_context` to `"spawn"`,
`"forkserver"` or `"fork"` if supported by your platform. Avoid `fork` after
CUDA or NCCL initialization. With `spawn` or `forkserver`, guard the training
entry point in custom Python scripts with `if __name__ == "__main__":`.
Large in-memory dataset indices may be copied into each worker.

### Automatic training acceleration

Add one setting to the existing runtime section for training or fine-tuning.

```toml
[runtime]
acceleration = "auto"
```

Use `"off"` for a reference run with ordinary PyTorch execution and the
standard sampler. It keeps the shared CPU neighbor builder and loader defaults.
Combining `"off"` with an enabled optional accelerator is a configuration error.
Leaving `acceleration` out preserves the previous individual controls.

With `"auto"`, explicit options take precedence over the startup heuristics.
For example, `triton_messages = false` disables message fusion alone and
`cuda_graph_buckets = []` disables capture. Explicit requests remain subject to
device, model and memory checks. Use the same configuration on every rank.
Before calibration, all ranks compare the training mode, epoch range, data
length, loss weights, parameter layout, graph settings, validation presence
and progress logging interval. Conflicts abort
startup before a rank can skip a collective required by its peers.

* The trainer estimates full batches per rank from the actual dataset,
  world size and remaining epochs. To amortize startup, it initially budgets
  32 such batches per requested bucket for local models and 64 for models
  with message layers. Below that budget automatic capture and JIT compilation
  stay off. These are heuristics. Benchmark short runs with the intended cache.
* On NVIDIA CUDA with deterministic mode off, the Möbius plugin selects
  available kernels from the model's actual layers, widths and precision.
  The trainer probes a small forward and backward pass before updates,
  including mixed derivatives for enabled force and virial losses. A recognized
  compiler failure disables the affected family. Unsupported devices or
  missing Triton can still use ordinary PyTorch. New shapes may trigger
  further compilation. Capture errors, device faults and nonfinite results
  during preflight propagate to the caller.
* Distributed runs with atom counts and more than one structure per rank
  balance global batches before calibration. For NCCL graph training, auto
  overlaps the network reduction with descriptor gradients when the startup
  budget is met, all parameters are trainable FP32, and both force and
  virial losses are active. Overlap has no per-rank batch size limit.
  Larger batches can still reduce the number of full training steps or
  increase graph memory requirements. Set `ddp_graph_overlap = false` for
  native DDP or `true` to request overlap explicitly. Check
  `reducer` in `logs/acceleration.json` for the effective choice.
  Gradient accumulation disables capture independently of message fusion.
* A shape-based estimate accounts for private graph pools, force workspaces
  and gradients. The planner uses the smallest rank budget, at most half of
  free device memory with at least 1 GiB left free. It drops buckets that
  do not fit and rechecks available memory before each first capture.
  A declined batch is unpacked and trained eagerly, without dummy atoms.
  This estimate cannot guarantee protection from out-of-memory errors.
* Automatic mapping is conservative. All training sources must be shuffled
  lazy XYZ files at least `lazy_threshold_mb` in size on read-only mounts.
  For immutable files on writable storage, explicitly set `data.mmap_xyz = true`
  after checking the filesystem. Worker counts stay under user control.

Inspect `logs/acceleration.json` for the plan, fallback reasons, selected
buckets and the latest epoch's replay counts. A full resume recomputes the
plan for the remaining work and current hardware. It may reuse matching
calibration data. Captured graphs are rebuilt. No model weights, training
precision, batch size or loss settings are changed by the policy.

### CUDA Graphs on one or more GPUs

For Möbius training with one CUDA device per process and
`gradient_accumulation_steps = 1`, enable automatic sizing in the existing
configuration. Both options below default to off and work independently.

```toml
[data]
balance_batches = true

[runtime]
cuda_graph_buckets = "auto"
cuda_graph_sample_size = 1024
cuda_graph_max_buckets = 6
```

Rank zero uses a private seeded RNG to sample up to `cuda_graph_sample_size`
training frames. Ranks divide the reads and count directed edges at the
model cutoffs in parallel. Rank zero simulates local batches including
any distributed balancing, splits them
to reduce padding across all three dimensions and broadcasts up to
`cuda_graph_max_buckets` capacities. With shuffling off it samples contiguous
global batches when the sample budget covers a full batch. Both limits must
be positive integers. The graph count limits captures per rank. It cannot
guarantee a specific GPU memory footprint. Reduce it if memory is tight.

The main process records the plan and calibration time in
`logs/cuda_graph_buckets.json`. Resume reuses the plan when file metadata,
data selection, cutoffs, neighbor limits, batch settings, seed and world
size match. Unseen shapes can fall back to eager execution.

To set capacities manually, a run with eight small periodic structures per
batch might use

```toml
[runtime]
cuda_graph_buckets = [
  [115, 4608, 2624],
  [128, 5888, 3392],
  [144, 7936, 4608],
]
```

Each row specifies the maximum **real atoms, directed radial edges and
directed angular edges in a whole batch**, including periodic images.
Choose the capacities from observed batch sizes for your cutoffs and data.
List smaller buckets first. RUNE uses the first row that fits all three
counts and preserves the sampler order. Padding lives in a disconnected
structure excluded from descriptor scaling, losses and metrics.

The first use of each bucket warms up and captures forward, loss and backward.
Gradient clipping, AdamW, validation and checkpointing run outside the graph.
Each captured bucket reserves GPU memory until training ends. Check the
per-epoch replay and eager counts before adding more buckets. Captures are
rebuilt after resume and floating-point reduction order can change.

Overflow, an empty edge set, a short final batch, no energy labels or missing
labels for a requested derivative select the ordinary training path for that
batch. Partial energy and virial masks are supported. CPU, other plugins,
and gradient accumulation use ordinary training throughout.
Use an empty list to disable capture even with automatic acceleration.

When all training sources use `lazy_xyz`, the graph loader builds compact
edge lists after calibration. It preserves periodic image order and checks
both per-atom neighbor limits. Batches that do not fit a bucket use the
unpadded lists in eager mode.

For shuffled training on large, immutable XYZ files, set
`data.mmap_xyz = true` to open each training file as a read-only mapping
in the worker. On supported systems RUNE requests random access to limit
unnecessary read-ahead. It keeps the same byte offsets, parsing, sampling
and labels, and uses buffered reads if mapping fails. Leave files in place
and unchanged until all workers exit. Benchmark the option on the target
filesystem, since page caching and remote storage affect its performance.

For unmapped shuffled lazy XYZ training with `frame_stride = 1`, automatic
acceleration uses `pread` where available on files at least `lazy_threshold_mb`
in size. The next indexed offset bounds each read, avoiding unnecessary
read-ahead on shared storage. The final frame, spans above 1 MiB and short
reads use the ordinary reader. Unsupported positional reads select that
reader for subsequent frames in the worker. Other I/O errors propagate.
`logs/acceleration.json` records whether the planner selected `pread_xyz`
for at least one source. Validation and sequential reads are unchanged.

When at least one graph bucket is selected, the training loader uses ordinary
host memory throughout. This avoids background pinned allocations during
capture. RUNE logs a notice if `data.pin_memory = true` was requested.
Training without buckets and the validation loader retain their pinning policy.

For [distributed training](training.md#distributed-execution), size buckets
for **one rank's batch**. Each rank can replay a different shape or run an
eager step independently. Global loss counts and DDP gradient reduction run
outside capture. Only real labeled components count towards the global means.
The main process logs replay, eager and cached graph totals summed over all
ranks. Each rank captures its own graphs on first use.

### Triton message fusion

Add `triton_messages = true` to the existing `[runtime]` table to opt in.
The option works with eager training, automatic or manual CUDA Graph
buckets and native DDP. The first training steps compile kernels for the
device. Subsequent steps reuse them. Triton must be available in the
training environment, with a version compatible with its PyTorch build.
The base package does not require Triton.

Möbius supports these kernels on NVIDIA compute capability 8.0 or later
in float32 and float64. Choose model dimensions for the physics. A group
still has to divide the scalar width evenly. The kernels tile the resulting
width and mask unused lanes, including odd and non-power-of-two widths.
The current execution plans select the following paths independently.

| Operation | Fused path |
|---|---|
| Scalar messages | Up to 256 hidden channels per group, one group reduction per row |
| Transient Cartesian vectors | Up to 128 channels, one direction gradient per edge |
| Persistent angular projections and transport | Orders 1–4, iterating over channel tiles as needed. Higher orders in the same block run in PyTorch |
| Message basis | 2–32 functions, counted directly by `message_basis_size` |
| Edge activation | SiLU or Swish double backward in training |
| RMS normalization | Training with scalar-state messages and widths 64, 128 or 256 |

A row wider than the supported scalar or vector tile uses PyTorch for that
operation. Other eligible paths remain available. Descriptor basis sizes
count from zero, so a configured maximum of 31 gives 32 functions.
The four-order harmonic kernel and seven core invariants have separate
shape requirements. See `kernels` in `logs/acceleration.json` for the selected
implementations and fallback reasons. The lists for `probes` and `transport`
start at order one. The plan shows selections at startup. Empty edges,
autocast and unsupported runtime layouts can bypass individual launches.

The kernels implement the mixed second derivatives used by force and
virial losses. They use atomic accumulation, so small floating-point
differences between runs are expected. CPU training, unavailable Triton,
deterministic mode at setup, and unsupported models retain PyTorch.
The trainer reports which paths are active. The individual switches used
without `acceleration = "auto"` retain their original compilation behavior.
Set the option to false to disable it.
Fusion adds no learned parameters or checkpoint keys. Exported evaluators
continue to use their own implementation.

### Descriptor fusion and distributed graph overlap

The two optimizations can be selected independently. For Titan with
one process per NVIDIA GPU, a starting configuration is

```toml
[data]
balance_batches = true
num_workers = 4

[runtime]
cuda_graph_buckets = "auto"
triton_messages = true
triton_descriptors = true
ddp_graph_overlap = true
```

The descriptor option has the same device and precision requirements as
message fusion. It reuses type-pair coefficients for energies and forces,
computes their fixed-geometry gradients as per-edge outer products,
evaluates fixed-geometry Chebyshev bases up to size 32, and specializes
the standard fourth-order real harmonics and their derivatives. With
222, 1111 and 112 active together at order four, it also fuses their
invariants with the four quadratic terms. Other orders and combinations
keep the corresponding PyTorch operations. The force and virial losses
support mixed second derivatives. The kernels assume the standard Möbius
harmonic coefficients. As with message fusion, allow time for compilation.

Distributed graph overlap requires CUDA Graph training, trainable radial
and angular tables, and one parameter dtype. DDP initializes the replicas.
The trainer replaces the native per-step reducer with two fixed all-reduces.
Network gradients start reducing while a second local graph propagates
the per-edge gradients into the two coefficient tables. Eager fallback
ranks issue the same two collectives in the same order. Both reductions
finish before gradient clipping and the optimizer update. The split reducer
fills the three label counts on the device so it needs no pinned host
allocation for normalization. The extra graph
and flat buffers consume memory per bucket. The normal reducer is used
when the option is off or its prerequisites are missing.

Neighbor construction now processes periodic images in bounded tiles
on the CPU. This applies to all configurations. Tune the number of loader
workers per rank against the CPU and storage resources of the training job.

### Learning-rate schedules

| `scheduler.name` | Parameters |
| --- | --- |
| `none` (default) | Constant learning rate |
| `cosine` | `min_learning_rate = 0.0`; the period uses `optimizer.epochs` |
| `step` | `step_size = 100`, `gamma = 0.5` |
| `plateau` | `patience = 20`, `factor = 0.5`, `min_learning_rate = 0.0` |

Schedulers advance at epoch boundaries. Changing a schedule changes training
history; full-state resume checks its compatibility. A new fine-tuning stage
selects its own optimizer and scheduler. For fine-tuning, set
`[finetune] checkpoint = "path/to/model.pt"`; do not manually enable
`runtime.resume_model_only`. See the
[fine-tuning guide](training.md#fine-tune-a-trained-model) for a complete example.

## Model plugin interface

Every model directory contains a `plugin.py` with an action-explicit contract:

```python
PLUGIN_NAME = "my-model"

def resolve_params(values: dict) -> dict: ...
def build_model(params: dict): ...
def get_ddp_options(params: dict) -> dict: ...
```

`resolve_params()` applies model defaults, validates user values, and returns a
serializable dictionary. `build_model()` constructs a `torch.nn.Module`.
`get_ddp_options()` returns only keyword arguments for
`DistributedDataParallel`.

A model may expose additional capabilities when they exist:

```python
def load_model(path, device=None): ...
def export_model(model, path): ...
def build_calculator(artifact, **kwargs): ...
```

## Adding a model

To develop another built-in model:

1. create a complete directory such as `rune/example/`;
2. implement `PLUGIN_NAME`, `resolve_params()`, `build_model()`, and
   `get_ddp_options()` in `plugin.py`;
3. keep the model's numerical code and external interfaces inside that
   directory;
4. set `plugin = "rune.example"` in `rune.toml`;
5. start it through the same CLI.

Shared code must not need a model-name switch. Model packages must not import
their sibling model packages.
