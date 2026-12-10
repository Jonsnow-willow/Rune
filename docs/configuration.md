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

This example trains Titan on silicon and oxygen. Adjust the element list and cutoffs for your data.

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

Select the persistent angular order with `state_l_max` and the number of
hidden-state exchanges with `message_layers` in `[model.params]`.
New checkpoints and native exports record these axes directly.

| Model | `state_l_max` | `message_layers` | Angular information used |
|---|---:|---:|---|
| Earth | 0 | 0 | Local invariant descriptor |
| Mars | positive | 0 | Local angular moments contracted into scalars |
| Moon | 0 | positive | Transient vectors contracted within each block |
| Titan | positive | positive | Local angular moments, Cartesian vector messages and persistent angular states |

The settings below control the modules that each variant actually evaluates.

| Module | Used by | Settings |
| --- | --- | --- |
| Descriptor, scalar encoder and energy head | All four | Element order, cutoffs and basis, `hidden_dim`, `blocks`, `ffn_dim`, activation and normalization |
| Local angular projection and scalar update | Mars, Titan | `state_l_max`, `angular_channels`, `message_dim` (width of the local update) |
| Scalar messages and transient vectors | Moon, Titan | `message_layers`, `message_groups`, `message_dim`, `pair_dim`, `message_basis_size`, `message_cutoff`, `angular_channels` |
| Angular transport between atoms | Titan | Uses the same orders, width and message depth as the preceding modules |

For example, with `plugin = "rune.potential"` in `[model]`, these settings build Titan:

```toml
[model.params]
elements = ["Fe", "C"]
state_l_max = 4
angular_channels = 32
message_layers = 2
```

`angular_channels` sets the common channel width (default 8). Moon can use
zero channels for scalar-only messages. A positive `state_l_max` requires
positive width and is limited by the descriptor's `l_max`. Setting the state
order to zero preserves the descriptor's local angular invariants and Moon's
transient vector branch.

For a shared-weight comparison, load a Titan checkpoint and use
`extract_submodel()` in memory. Each result is an independent model, including
its descriptor scaler.

```python
from rune.potential.plugin import load_model

full_model = load_model("checkpoints/best.pt", device="cpu")
local_invariant = full_model.extract_submodel(angular_state=False, messages=False)
local_angular = full_model.extract_submodel(messages=False)
scalar_state_messages = full_model.extract_submodel(angular_state=False)
```

The same checkpoint can also be exported for GPUMD. Loading a historical
Möbius-OAM checkpoint requires a separate migration. The archived EQ weights
were trained with a different message kernel from Titan.

## Shared sections and defaults

The model plugin resolves `[model.params]`. The following common settings are
handled by the training workflow. Omitted settings use the listed defaults.

| Section | Settings and defaults |
| --- | --- |
| `data` | `train_file = "train.xyz"`, optional `test_file`, `batch_size = 5`, `num_workers = 0`, `shuffle = true` |
| `data` loading | `data_format = "auto"` (`eager` and `lazy_xyz` also supported), `lazy_threshold_mb = 512`, `frame_stride = 1`, optional `max_train_frames` / `max_test_frames` |
| `data` workers | `pin_memory = "auto"`, `persistent_workers = "auto"`, `prefetch_factor = 2` |
| `data` indexing | `index_dir = ".rune_index"`, `cache_index = true` |
| `optimizer` | AdamW: `epochs = 500`, `learning_rate = 0.001`, `weight_decay = 0.0001`, `beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8` |
| `loss` | `energy = 1.0`, `forces = 1.0`, `virial = 0.1` |
| `runtime` | `device = "auto"`, `seed = 42`, `gradient_accumulation_steps = 1`, optional `gradient_clip_norm` |
| `runtime` checkpoints | `save_every = 1`, `keep_every = 0`, `export_every = 0`; optional `resume` path |
| `runtime` initialization | `resume_model_only = false`, `resume_reset_best = false`, `compute_descriptor_scaler_once = true`, optional `descriptor_scaler_max_batches` |
| `runtime` logging | `progress_log_interval = 0` |

`train_file` may be a list. `train_repeats` supplies one positive integer per
training source; omission means one copy of each. The test dataset is a single
file and is not repeated. See [mixed data](training.md#mixed-training-data).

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
