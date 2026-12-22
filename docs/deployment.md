# Export and GPUMD deployment

[Documentation](README.md) · [Inference with ASE](inference.md)

To run [Earth, Mars, Moon or Titan](../models/README.md) in GPUMD, export the
RUNE `.pt` weights to `mobius.txt`, compile GPUMD with the Möbius CUDA
adapter and prepare the simulation inputs.

Run the preparation commands below from the RUNE project root, using the
Python environment configured for [ASE inference](inference.md). Export works
on CPU. Compile GPUMD with a CUDA toolchain targeting your NVIDIA GPU, then
run simulations on that GPU. Native inference does not require Python,
PyTorch, or LibTorch.

## Export a checkpoint

The example exports each model to its own directory under `runs/gpumd/`.
For your own model, pass the path to its training checkpoint to `load_model`.

```bash
python - <<'PY'
from rune.potential.plugin import load_model, export_model

for name in ("earth", "mars", "moon", "titan"):
    model = load_model(f"models/mobius-oam-{name}/model.pt", device="cpu")
    export_model(model, f"runs/gpumd/{name}/mobius.txt")
PY
```

Each file starts with `mobius`, the element count and the element symbols in
model order. The `ints`, `reals` and `tensors` sections follow, each with an
entry count. The file ends with `END`. The evaluator selects the architecture
from two integer fields and checks the corresponding weights.

| Model | `state_l_max` | `message_layers` | Export directory |
|---|---:|---:|---|
| Earth | 0 | 0 | `runs/gpumd/earth/` |
| Mars | 4 | 0 | `runs/gpumd/mars/` |
| Moon | 0 | 2 | `runs/gpumd/moon/` |
| Titan | 4 | 2 | `runs/gpumd/titan/` |

Use the exporter and native adapter from the same RUNE checkout. When updating
a deployment, regenerate `mobius.txt` from the checkpoint and rebuild GPUMD in
a clean source tree. The checkpoint itself stays unchanged.

## Compile GPUMD with Möbius

Install the adapter in a separate checkout of the tested GPUMD revision.

```bash
git clone --no-checkout https://github.com/brucefan1983/GPUMD.git runs/GPUMD
git -C runs/GPUMD checkout fd805e1b01f31138039b64d6b3342a31cd8649aa
python -m rune.potential.install_gpumd runs/GPUMD
```

The installer copies the native sources from `rune/potential/src/` into this
checkout and adds registration and build hooks. Build the executable with
the CUDA architecture of your GPU. The following command targets an A100.

```bash
make -C runs/GPUMD/src -f makefile_mobius gpumd CUDA_ARCH=-arch=sm_80
```

All Möbius variants use the same evaluator. It reads model dimensions
and weights from `mobius.txt` at runtime. The build retains other
potential types and defaults to FP64.

You can also build with CMake after installing the adapter.

```bash
cmake -S runs/GPUMD -B runs/GPUMD/build-mobius \
  -DGPUMD_MOBIUS=ON -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build runs/GPUMD/build-mobius --target gpumd -j 4
```

Set `CMAKE_CUDA_ARCHITECTURES` to match your GPU.
With `GPUMD_MOBIUS` disabled, the native evaluator is not compiled.

### Single-precision evaluation

See [GPUMD benchmarks](gpumd-benchmarks.md) for FP32 step times, memory
measurements and validation on Earth, Mars, Moon and Titan.

Use the same `mobius.txt` for either precision. To build with FP32, add
`MOBIUS_FP32=1` to the Make command or `-DGPUMD_MOBIUS_FP32=ON` to the
CMake configuration. The startup message reports the selected precision.

```bash
make -C runs/GPUMD/src -f makefile_mobius gpumd CUDA_ARCH=-arch=sm_80 MOBIUS_FP32=1
```

Make replaces the executable in `src/`. To keep both binaries, use separate
CMake build directories.

```bash
cmake -S runs/GPUMD -B runs/GPUMD/build-mobius-fp32 \
  -DGPUMD_MOBIUS=ON -DGPUMD_MOBIUS_FP32=ON -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build runs/GPUMD/build-mobius-fp32 --target gpumd -j 4
```

The FP32 build stores edge vectors and model tensors in single precision.
Positions, neighbor searches, per-edge ZBL terms and output sums use double
precision. The message cutoff uses double precision for the distance and
the gap to the cutoff. It evaluates the half-angle sine and cosine in FP32
from the nearer endpoint to avoid cancellation close to the cutoff.

The FP32 evaluator selects precompiled kernels from the dimensions in
`mobius.txt`. No extra build flags or model conversion are needed. Models
with other dimensions use the general kernels.

The four published models use 13 radial channels with 17 basis terms and
9 angular channels with 13 basis terms. The packed direct path computes
each Chebyshev basis and its distance derivative once per edge and cutoff.
The evaluator packs a second copy of the coefficients with contiguous
channels when loading these models (10.2 MiB for 89 elements). Each warp
evaluates one of the ten invariants across 32 atom/channel rows.

Mars uses its projected directions only to compute squared norms. The
force pass reconstructs these directions from the stored moments, saving
two 24 × 32 FP32 buffers per atom (234 MiB at 40,000 atoms).

All four models evaluate the 24 order-four basis components in shared
memory and immediately accumulate the angular moments. This saves 96 bytes
of temporary storage per directed edge. Titan also writes the scaled
harmonics for its equivariant messages in the same pass. Moon and Titan
share gate values across a warp of 32 threads, and Titan evaluates each
angular order separately.

For 256 → 512 → 256 residual blocks with SiLU activation, the FP32
evaluator processes up to 21,760 atoms per tile. For tiles with at least
128 atoms, one kernel combines the 256 → 512 projection and SiLU in
each pass. It uses FP32 multiply-adds and avoids a round trip to device
memory for the raw projection. Smaller tiles use cuBLAS and a separate
activation kernel. The evaluator saves SiLU derivatives
for the force calculation and adds the residual gradient during the
normalization backward pass. The two temporary projection buffers use
at most 63.75 MiB per block. Saved activations and inputs still scale
with the number of atoms.

The FP32 evaluator keeps a transposed copy of large projection weights
so cuBLAS can read both operands without transposing them in either pass.
For Titan, the extra weights use about 6.7 MiB with direct gates and
7.1 MiB with splines. The exported model format is unchanged.

### Earth direct FP32 evaluation

For fully periodic orthogonal boxes large enough for the cached neighbor
list, Earth walks the Verlet rows directly. A CUDA block filters candidates
in shared memory and accumulates radial descriptors and angular moments.
The force kernel recomputes distances, basis functions and derivatives,
evaluates ZBL and accumulates forces and virials directly. It avoids
packing the active edge list, storing per-edge derivatives and building
an incoming edge index. The default still computes all per-atom virials.

This path requires the Earth polynomial tables, 6 Å radial and 5 Å angular
cutoffs, the published basis sizes and no pair-specific ZBL parameters.
Other cases keep the packed evaluator. The specialized angular kernels
compare the exported FP32 polynomial tables against compiled constants
at load time. Regenerate those constants with
`python tools/generate_earth_descriptor.py /path/to/earth.txt`.

For controlled comparisons:

- `RUNE_MOBIUS_EARTH_WALK=0` keeps packed edges.
- `RUNE_MOBIUS_EARTH_DESCRIPTOR=0` selects the generic descriptor kernels
  and disables the direct walk.
- `RUNE_MOBIUS_EARTH_NN=0` restores separate normalization. Mode `1`
  combines normalization with the expansion and caches inverse RMS for
  the force pass. Mode `2` also combines contraction, bias and residual
  addition. The default uses mode 1 below 21,760 atoms and mode 2 above
  or at that size. These modes use FP32 multiply-adds.
- `RUNE_MOBIUS_EARTH_PIPELINE=0` disables double buffering and the fused
  RMSNorm adjoint independently of the network mode. The default uses
  pipelined weight loads for the backward expansion and mode 2 forward
  contraction on tiles of at least 8,192 atoms. At 16,384 atoms per tile
  the backward contraction also applies the RMSNorm derivative and adds
  the residual gradient. Short final tiles choose their own path. GPUs
  below compute capability 8.0 use synchronous weight loads.

### Moon and Titan local FP32 evaluation

Moon and Titan use the same 256 → 512 → 256 SiLU residual kernels before
message passing. The network modes and tile thresholds above apply here
through `RUNE_MOBIUS_MESSAGE_NN` and `RUNE_MOBIUS_MESSAGE_PIPELINE`.
For Titan with tiled gates, replay uses the inverse RMS saved by the
forward pass. The full activation cache remains unnecessary.

Both models use the specialized angular polynomials when the exported
tables and descriptor dimensions match. Titan also propagates gradients
from the directional states through the moments and spherical harmonics.
Set `RUNE_MOBIUS_MESSAGE_DESCRIPTOR=0` to select the generic descriptor
kernels. Message passing always uses packed edges, including when pair
splines are disabled or exceed their budget.

### Optional total virial

Setting `RUNE_MOBIUS_TOTAL_VIRIAL=1` requires installing
the adapter into a compatible GPUMD v5.9.1 tree and rebuilding. It permits
aggregate virials only on interior NVE steps with one Möbius potential,
no fixed or moving group, and no actions except `dump_thermo` and
`dump_restart`. A log message confirms use. Initial and final evaluations
keep per-atom virials. Leave this option unset for normal runs.

### Message memory and single-GPU capacity

Moon processes up to 65,536 edges per tile in its direct edge network.
With splines, Moon evaluates eight scalar and 32 vector gates inside the
aggregation kernel. The force kernel evaluates the same cubic polynomials
and their derivatives again. This avoids saving per-edge gates and unit
vectors across layers. The specialization requires a 256-wide scalar state,
eight groups, 32 vector channels and no propagated angular state.

For single-image neighbor lists, Moon builds a reverse edge index each
step (four bytes per directed edge). Both message layers use it to sum
gradients by atom while keeping each edge's original species order and
virial contribution. Force gathering reuses the same index. Multi-image
cells and lists with missing reverse edges use atomic accumulation for
message gradients.

Titan processes 40,960 edges per direct tile or 131,072 per spline probe
tile. Its direct backward pass uses up to 100 MiB for the two temporary
tile buffers. The spline backward pass uses up to 36 MiB for the first
probe tile and 128 MiB for the second. Both paths overwrite consumed gate
values with their gradients. Each layer releases its cache after its force
calculation.

With the standard angular basis and single-image lists, Titan's untiled
spline path uses the same reverse index as Moon. It sums scalar gradients
by atom and combines the two probe contributions when both directions of
a pair fall in the same probe tile. Pairs split across tiles still use
atomic adds. Tiled gates skip the reverse index to preserve memory capacity.
On paths that use atomic adds for the 256-channel scalar gradient, CUDA 12
or later on compute capability 9.0 and above groups four adjacent channels
per thread. Each channel still accumulates in FP32.

For a memory-limited FP32 Titan run, start GPUMD with

```bash
RUNE_MOBIUS_RECOMPUTE_GATES=1 ./gpumd
```

This option discards gates and edge geometry after each angular message
layer except the last. It rebuilds them from saved atom features and the
same edges in the force pass. The default keeps them to save computation.
For Titan this trades one extra gate evaluation for about 1 KiB less live
storage per directed edge. With splines, the 256-channel angular gate
matrix uses 64-bit offsets so it can exceed 2³¹ elements. Other tensor
size checks still apply. Direct fallback may require substantially more
memory. Size the simulation for the densest configuration you expect.

For larger Titan cells use the tiled FP32 spline path.

```bash
RUNE_MOBIUS_TILE_GATES=1 ./gpumd
```

This option includes gate recomputation. By default the angular gate
matrix holds at most 131,072 directed edges (128 MiB at 256 FP32 channels)
in both passes. Set `RUNE_MOBIUS_TILE_EDGES` to a positive integer to
change that limit. The adapter estimates the number of active centers
per tile and handles neighbor rows that cross tile boundaries.

For Titan the adapter regenerates normalized harmonics in each tile and
converts their gradients to Cartesian edge derivatives before reusing the
buffer. It evaluates the eight scalar gates within aggregation and replays
angular radial values, descriptor slopes and local SiLU derivatives in
the backward pass. Weights, spline resolution and cutoff checks stay
unchanged. Extra computation can increase step time.

For comparisons, set `RUNE_MOBIUS_STREAM_HARMONICS=0`,
`RUNE_MOBIUS_STREAM_SCALAR=0` or `RUNE_MOBIUS_REPLAY_RADIAL=0` to retain
the corresponding arrays. Set `RUNE_MOBIUS_SCRATCH_STATS=1` to print
cumulative peak live and reserved scratch bytes after each evaluation.
Reserved bytes include idle cached buffers. Measure process memory
separately to include the model, neighbor storage and other GPU users
within GPUMD.

Tiling the angular gates requires a spline frame with four angular
orders and 32 channels. When a frame falls back to direct evaluation,
the gate matrix can still grow to the full edge count. Check the
reported spline selection and leave memory headroom for changes in
density, species and neighbor counts. Do not force direct evaluation
when relying on the tiled memory bound.

### Neighbor and ZBL evaluation

For large periodic cells, the adapter caches a candidate neighbor list
out to the largest descriptor cutoff plus a 1 Å skin. It rebuilds the
list when an atom moves at least 0.5 Å from its reference position or
the box or periodicity changes. Small cells use explicit image enumeration.

FP32 models that propagate angular states (Titan) use cell order in the
large-box path. Each neighbor rebuild refreshes the permutation. The
adapter gathers positions and types each step and adds energy, forces and
virials directly to their original GPUMD indices. The displacement check
also stays in GPUMD order. Set `RUNE_MOBIUS_SPATIAL=0` to disable this
optimization or `RUNE_MOBIUS_SPATIAL=1` to try it on other FP32 models.
Small cells keep their original order.

One warp handles each candidate row. Each step filters that row once and
packs the current neighbors into a compact list. The adapter reuses the
row offsets when every row keeps its length. It always updates neighbor
identities, vectors and message cutoffs. In FP32 the temporary storage
uses 16 bytes per candidate plus 8 bytes for models with message layers.

For FP32 systems with at least 262,144 directed edges and an average
of at least 16 edges per atom, eight threads per atom reduce forces and
all nine virial components in double precision. The evaluator builds an
index of incoming edges from the current neighbor identities each step.
It uses one extra integer per edge and per atom, plus scan workspace.
Smaller or sparser lists and FP64 builds retain the per-edge atomic updates.

ZBL screening lengths and prefactors are computed once per element pair.
For at least 4,096 directed edges with a common ZBL cutoff, the FP32
adapter first gathers short edges on the GPU. Smaller lists and flexible
pair cutoffs use direct evaluation. Both paths retain double precision
for the screened potential and its derivative.

### FP32 evaluation defaults

GPUMD uses ordered element-pair splines by default for Moon and Titan.
Earth and Mars use direct evaluation. The evaluator reads `message_layers`
from the exported model, so custom models with message layers also default
to splines. This applies to single- and mixed-element simulations.

Leave `RUNE_MOBIUS_SPLINE` unset for automatic selection. Set it to `0`
to force direct evaluation or `1` to request splines for any FP32 model.
FP64 always uses direct evaluation.

With splines enabled, the adapter builds one table per ordered pair present in
the simulation. For example, SrTiO₃ needs nine pairs, with separate
weights for Sr→O and O→Sr. Each edge selects the same pair in the energy
and force calculations. Changing the set of elements rebuilds the tables.
Reordering atoms or changing their types within the same set reuses them.

The default coefficient budget is 512 MiB per potential. With 4,096
intervals per table, Titan uses about 34.4 MiB per ordered pair, or
309.4 MiB for SrTiO₃. Four elements need 550 MiB. If the tables exceed
the budget, GPUMD prints a message and uses direct evaluation. Set
`RUNE_MOBIUS_SPLINE_MIB=1024` to allow up to 1 GiB of coefficients on
a GPU with enough memory for the tables and the rest of the simulation.
Mixed-element lookup also stores one 32-bit pair index per directed edge.

All four published models tabulate the learned Chebyshev sums for the
radial and angular descriptor channels, including their individual cutoffs.
Moon and Titan tabulate scalar gates through the sigmoid. Moon also
tabulates vector gates. The outer message cutoff and its derivative stay
explicit.

Titan's first message block starts with a linear map from nine angular
moment channels to 32 direction channels per order. At table setup the
adapter multiplies each center and neighbor block of the probe weights
by that map. The first gate projection then uses 72 inputs per edge
(two endpoints × four orders × nine channels). The corresponding force
contribution goes directly to the moments. The second block still needs
all 256 inputs because its directions include the first block's updates.
Both blocks evaluate angular probes and the final tanh on the current
atomic environment.

The adapter fits cubic splines using analytical slopes. It checks values
and derivatives at endpoints, midpoints and independent quarter points.
Each pair has its own valid ranges extending inward from the respective
cutoffs until the first failed interval. A descriptor channel outside its
table's range uses the original polynomial. If any edge falls outside
its pair's validated message gate range, the entire frame uses direct
evaluation. The next frame checks the ranges again.

The approximation and changes in FP32 summation order can slightly change
results. Switching between methods can introduce a small energy difference.
Check forces and NVE energy conservation on your system before production use.

## Run a simulation

Place `model.xyz` and `run.in` beside the exported `mobius.txt` in the
directory for your model. The example below shows the layout for
[Moon](../models/mobius-oam-moon/README.md).

```text
runs/gpumd/moon/
├── mobius.txt
├── model.xyz
└── run.in
```

All four architectures use the same line in `run.in`.

```text
potential mobius.txt
```

Complete the other GPUMD inputs for your system, ensemble, temperature, time
step, and requested outputs, then run the built executable in that simulation
directory. The evaluator calculates atomic energies, conservative forces, and
virials, including periodic images in small cells and the configured ZBL term.

The evaluator requires a potential for the full system and reports an error
if a neighbor count exceeds the configured limit.

Of these models, only Earth supports heat current and HNEMD.
The GPUMD commands `compute_hac`, `compute_hnemd`, `compute_hnemdec`,
`compute_shc` and `compute ... jp` require both `state_l_max = 0` and
`message_layers = 0`. Mars has angular states, Moon has message layers and Titan has both.

## Verify the build

Run these checks from the RUNE root after the Make build. Set the test
architecture to match the build. The integration tests need the absolute
binary path because each simulation runs in its own directory.

```bash
export RUNE_GPUMD_BINARY="$PWD/runs/GPUMD/src/gpumd"
export RUNE_GPUMD_TEST_CUDA_ARCH=sm_80
PYTHONPATH="$PWD:$PWD/tests" python -m unittest -v \
  test_published_models test_mobius_export test_mobius_gpumd
```

The tests check the published recipes and ASE predictions, exercise all four
architectures and compare each saved frame against FP64 RUNE. They check
per-atom energies, forces and all nine components of the total virial after
accounting for the transposed virial convention. Absolute and relative
tolerances are both `2e-9` for the FP64 comparisons.

For FP32 checks, set `RUNE_GPUMD_FP32_BINARY` to the absolute path of the
single-precision executable and rerun the tests. Set `RUNE_GPUMD_BINARY`
as well for the comparison between the two native precisions.

For a large-cell FP32 regression, set `RUNE_GPUMD_FP32_BASELINE` to a reference
FP32 GPUMD executable and `RUNE_GPUMD_FP32_BINARY` to the new one. Run

```bash
PYTHONPATH="$PWD:$PWD/tests" python -m unittest -v test_mobius_gpumd.NativeGPUMDLargeSiTests
```

The tests run one NVE step on 11,664 rattled Si atoms and on a 625-atom
SrTiO₃ cell with 0.05 Å Gaussian displacements. They compare atomic
energies, forces and virials against direct FP32 evaluation for all four
models, including the default spline selection and both overrides.
Earth, Moon and Titan also exercise a one-atom final network tile.
Earth additionally covers a 38,911-atom cell with a partial 64-row
block in the fused backward pass.

To test the optional v5.9.1 virial hook and the transition back to
per-atom output, set `RUNE_GPUMD_TEST_TOTAL_VIRIAL=1` with the FP32
binary and run `PYTHONPATH="$PWD:$PWD/tests" python -m unittest -v test_mobius_total_virial`.

### Optional large Titan regression

With `RUNE_GPUMD_FP32_BINARY` set to an absolute path, run the following
from the repository root on a GPU with enough free memory for 120,000
atoms (tested on a 32 GB RTX 5090).

```bash
RUNE_GPUMD_TEST_LARGE_TITAN=1 python -m unittest discover -s tests -p test_mobius_gpumd.py -k test_titan_wide_gate_rows
```

The test compares all atomic outputs of a 40,000-atom SrTiO₃ cell with
three periodic copies. The replicated cell runs both gate recomputation
and tiled gate evaluation.
Its angular gate tensor exceeds the signed 32-bit element limit.

### Standalone FP32 force check

From the repository root, set the CUDA architecture to match the target GPU.
The following example uses an RTX 5090.

```bash
nvcc -std=c++17 -O3 -arch=sm_120 -DMOBIUS_FP32=1 -Irune/potential/src \
  tests/native/mobius_force.cu rune/potential/src/force.cu -o /tmp/mobius_force
/tmp/mobius_force
```

This checks both accumulation paths against exact sums, including preexisting
outputs, an isolated atom, changed destination indices and unequal incoming
and outgoing edge counts.
