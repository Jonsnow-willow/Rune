# RUNE and Möbius architecture

RUNE provides a common training and fine-tuning workflow for atomistic
potentials. Möbius variants differ in the states they retain at each atom and
whether they exchange hidden features between atoms. The
[Möbius-OAM model cards](../models/README.md) describe specific trained weights,
their configurations and their evaluation results. An architecture selector
alone does not identify a trained model.

## RUNE workflow and ownership

A run directory contains `rune.toml` and the input data or paths to those data.
The [CLI](../rune/cli/run.py) reads the configuration, imports the selected model
plugin, resolves its parameters and constructs the model. The shared trainer
then handles energy, force and virial fitting, with single-process or
distributed execution. The current training path is specific to potential
fitting.

```mermaid
flowchart LR
    C["rune.toml"] --> CLI["CLI: configuration and orchestration"]
    CLI --> P["Model plugin: resolve parameters and build model"]
    P --> T["Train or fine-tune"]
    D["Extended XYZ data"] --> B["Dataset, neighbors and batches"]
    B --> T
    T --> K["Checkpoint and metrics"]
    K --> A["Model-owned ASE Calculator"]
    K --> X["Möbius text export"]
    X --> G["Native CUDA evaluator in GPUMD"]
```

| Component | Responsibility |
|---|---|
| [`cli/run.py`](../rune/cli/run.py) | Validate common configuration and dispatch commands. |
| [`datasets/`](../rune/datasets/) | Read structures and labels, construct periodic neighbor geometry and form batches. |
| [`training/`](../rune/training/) | Training, fine-tuning, losses, optimization and epoch execution. |
| [`runtime/`](../rune/runtime/) | Distributed execution, checkpoint state, logging and random state. |
| [`potential/`](../rune/potential/) | Model parameters, descriptors, network, derivatives and external interfaces. |

Each model plugin exposes `resolve_params()`, `build_model()` and
`get_ddp_options()`. Loading, export and Calculator construction are optional
model capabilities. The CLI loads the plugin named in the run configuration.

Checkpoints record the plugin identity, resolved model parameters, run
configuration, model weights, optimizer and scheduler states, epoch, metrics
and random state. Full-state continuation checks the plugin and parameters;
weights-only fine-tuning starts a new optimization history. See
[`runtime/checkpoint.py`](../rune/runtime/checkpoint.py) and
[`training/finetune.py`](../rune/training/finetune.py).

## Common Möbius energy model

All four variants sum atomic energies and can include a short-range ZBL
repulsion term.

$$
E_\theta(\mathcal X)
=\sum_i\left[\varepsilon_{i,\theta}^{\mathrm{learned}}(\mathcal X)
+\varepsilon_i^{\mathrm{ZBL}}(\mathcal X)\right],
\qquad
\mathbf F_i=-\frac{\partial E_\theta}{\partial\mathbf R_i}.
$$

The inputs are element identities, positions and the periodic cell. Radial and
angular neighbor lists retain periodic image displacements. The
[Möbius descriptor](../rune/potential/descriptor.py) uses element-pair-dependent
radial functions and angular moment contractions to obtain local rotational
invariants. Its Chebyshev basis and moment contractions follow the
[GPUMD descriptor conventions](https://github.com/brucefan1983/GPUMD/blob/a8416f3466bc35741a33669a948cc3569d2c6be7/src/utilities/nep_utilities.cuh).

The descriptor is scaled by the stored `q_scaler`, projected to a shared hidden
space, combined with an element embedding and processed by local residual
blocks. An element-specific linear head reads the final normalized hidden
state into an atomic energy. The expensive hidden representation is shared
across elements; this does not mean that separate network blocks share their
weights.

Forces and virials are derived from this same energy. The PyTorch path uses
automatic differentiation for network partial derivatives and analytical
contraction for descriptor geometry. Moon and Europe also contribute explicit edge
derivatives from message passing. Mars and Europe include derivatives through
their angular states. These paths are combined in
[`model.py`](../rune/potential/model.py), rather than fitting a separate force
output. RUNE returns a nine-component virial per structure; its ASE interface
converts the total virial to stress using $\boldsymbol\sigma=-\mathbf W/V$.

## Möbius variants

| Node representation | Local | With hidden-state messages |
| --- | --- | --- |
| Scalar between blocks (`state_l_max = 0`) | Earth | Moon |
| Scalar and angular (`state_l_max > 0`) | Mars | Europe |

Set `message_layers = 0` for local models and a positive depth for message
passing. All four use geometric neighbors in the descriptor. The shared width
`angular_channels` sets the number of angular channels in Mars and Europe
and the number of transient vector channels in Moon.

Earth, Mars, Moon and Europe share the descriptor, scalar encoder and energy
head. Mars's angular encoder mixes radial channels independently at each
order, and its atomwise update reads squared norms. Europe's first operation
after the shared encoder is this complete Mars update. The resulting angular
state also initializes its message blocks.

Every Europe block computes Moon's grouped scalar message and its mixed
Cartesian vector `v` using the same edge kernel and parameter shapes. At
first order Europe adds `v` to the previous state and the gated sum of
neighbor states. Higher orders receive gated neighbor states and edge
harmonics. Angular gates read the shared edge embedding and the projections
of the endpoint states onto the edge harmonics. The updated first-order norm
feeds Moon's scalar update. Higher-order norms add a bias-free projection to
the same update's preactivation.

The descriptor's orthonormal first-order basis is `k*(z,x,y)`, with
`k = sqrt(3/(4π))`. Europe applies that map to Moon's Cartesian message
before adding it to the state and divides the resulting squared norm by
`k²` at the Moon readout.

Removing the message blocks leaves Mars's local update. Removing the angular
state leaves Moon's transient vector calculation at every layer. Removing
both leaves Earth. [Configuration and shared-weight restrictions](configuration.md#möbius-architectures)

## ASE and native GPUMD deployment

The [ASE Calculator](../rune/potential/interface/calculator.py) uses the PyTorch
model for energy, force and stress evaluation. The separate
[exporter](../rune/potential/export.py) writes `mobius.txt` for all four variants,
including the two axes, element order, dimensions, descriptor definitions, scaler,
ZBL settings and parameters.

The optional [GPUMD adapter](../rune/potential/install_gpumd.py) installs an explicit
CUDA evaluator that reads the model dimensions at runtime. It uses cuBLAS for
dense projections and does not require PyTorch or LibTorch during native
inference. The current native implementation uses double precision, reuses
scratch storage and caches candidate neighbors. Numerical comparisons must
use the same exported parameter values and account for arithmetic precision
and the transposed atomic-virial conventions between RUNE and GPUMD. See the
[deployment instructions](deployment.md) and
[integration tests](../tests/test_mobius_gpumd.py).

The native interface rejects neighbor overflow, unsupported partial-system
potential assignments and intermediate workloads outside its 32-bit indexing
range. The native Earth variant is the only one that currently accepts the
heat-current observables `compute_hac`, `compute_hnemd`, `compute_hnemdec`,
`compute_shc`, and `compute ... jp`.
Interface parity covers energy, forces and total virial. Validation of the
atomic heat-current partition and long-time transport requires separate tests.

## Architecture and model evidence

Implementation tests establish behavior for their tested inputs, configurations
and precisions. Prediction errors, material coverage and simulation stability
belong to a particular trained checkpoint and evaluation protocol. The
[model cards](../models/README.md) keep those identities separate from the generic
architectures described here. In particular, timings from small or randomly
initialized architecture configurations cannot be combined with a different
trained checkpoint's errors to form a speed–accuracy comparison.
