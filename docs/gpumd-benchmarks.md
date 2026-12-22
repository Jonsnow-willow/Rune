# Native Möbius FP32 benchmarks in GPUMD

## Step time against the merged FP32 evaluator

The baseline is Rune [`91e2ba1`](https://github.com/Jonsnow-willow/Rune/commit/91e2ba14b34d617d02b5f6a116d19493c0f38468),
the merge of [PR #1](https://github.com/Jonsnow-willow/Rune/pull/1).
Both builds used the same exported Möbius-OAM weights, input files and
GPUMD revision. Earth and Mars use direct evaluation. Moon and Titan
use ordered element-pair splines by default in the optimized build.
These are end-to-end comparisons of each build's FP32 defaults.

| Cell | Model | Baseline (ms) | Optimized (ms) | Speedup |
| --- | --- | ---: | ---: | ---: |
| 11,664 Si | Earth | 3.047 | 1.748 | 1.74× |
| 11,664 Si | Mars | 3.441 | 2.230 | 1.54× |
| 11,664 Si | Moon | 23.526 | 3.593 | 6.55× |
| 11,664 Si | Titan | 107.746 | 15.760 | 6.84× |
| 40,000 SrTiO₃ | Earth | 13.393 | 5.459 | 2.45× |
| 40,000 SrTiO₃ | Mars | 15.242 | 6.869 | 2.22× |
| 40,000 SrTiO₃ | Moon | 143.621 | 13.000 | 11.05× |
| 40,000 SrTiO₃ | Titan | 661.490 | 82.239 | 8.04× |

Times are median milliseconds per NVE step. Speedup is the baseline
median divided by the optimized median. Each build ran three times per
case in alternating order, with 10 warmup steps followed by 20 timed
steps at 1 fs. The timer covers GPUMD's second run, including integration,
neighbor maintenance and thermodynamic output every 10 steps. It excludes
model loading and initial spline construction. No profiler or trajectory
dump was active during timing.

## Reproduction

- One RTX 5090, CUDA 13.3, GPUMD `fd805e1b` (reports version 5.9.1).
  Use separate GPUMD trees for the two Rune revisions and the
  [FP32 CMake instructions](deployment.md#single-precision-evaluation)
  with `CMAKE_BUILD_TYPE=Release` and `CMAKE_CUDA_ARCHITECTURES=120`.
  Leave the `RUNE_MOBIUS_*` overrides unset.
- Si uses a 9 × 9 × 18 repeat of the eight-atom cubic diamond cell
  (5.43 Å), with ASE Gaussian displacements of 0.05 Å using seed 42.
  Initialize velocities with `velocity 300 seed 12345`.
- SrTiO₃ uses a 20 × 20 × 20 repeat of the five-atom cubic perovskite
  cell (3.905 Å). Apply Gaussian displacements with a standard deviation
  of 0.05 Å using NumPy `RandomState(17)` and wrap the positions. Use
  `default_rng(12345)` to draw normal velocities scaled by the inverse
  square root of each mass, remove center-of-mass velocity and rescale
  to 300 K. Read those velocities from the input file.

## What changed

Earth evaluates descriptors and forces directly from cached neighbor
rows on eligible cells. Mars reconstructs local directions from moments
during backpropagation. Moon streams scalar and vector spline gates.
Titan folds the first direction projection into its probe weights and
uses cell ordering for locality. Both models reuse reverse edges for
message gradients and force gathering on eligible cells. They share the pipelined
FP32 residual kernels and analytical angular polynomials when model
dimensions and tables match.

## Memory and capacity

NVML process memory sampled approximately every 5 ms during separate
five-step runs on 40,000 SrTiO₃ atoms peaked at 2.62 GiB for Moon and
10.14 GiB for Titan with default settings. With
[`RUNE_MOBIUS_TILE_GATES=1`](deployment.md#message-memory-and-single-gpu-capacity),
Titan reconstructs gates, harmonics and descriptor data in bounded tiles.
This trades additional computation for lower peak memory.

With 131,072-edge tiles, Titan completed five NVE steps on 550,000
SrTiO₃ atoms at 29.98 GiB with finite thermodynamic output. These
short runs do not establish long-term stability or a general atom limit.
Higher density, additional species or direct fallback can require more
memory.

## Correctness checks

The [FP32 regression suite](deployment.md#optional-large-titan-regression)
checks direct and spline modes, fallback, split neighbor rows, partial
network tiles and 120,000-atom Titan indexing. The neighbor harness
exercises 23 frames per architecture, including neighbor reuse and rebuilds.

In separate one-step runs on both benchmark cells, all four models
passed the per-atom comparisons against the FP32 baseline above. The
largest absolute differences across the eight cases were 6.68 × 10⁻⁶ eV
per atom, 1.89 × 10⁻⁵ eV/Å per force component and 5.13 × 10⁻⁵ eV per
virial component. Each run used the same initial conditions and 1 fs
timestep as its timing run.
