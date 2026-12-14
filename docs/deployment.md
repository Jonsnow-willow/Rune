# Export and GPUMD deployment

[Documentation](README.md) · [Inference with ASE](inference.md)

To run [Earth, Mars or Moon](../models/README.md) in GPUMD, export the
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

for name in ("earth", "mars", "moon"):
    model = load_model(f"models/mobius-oam-{name}/model.pt", device="cpu")
    export_model(model, f"runs/gpumd/{name}/mobius.txt")
PY
```

Each file starts with `mobius`, the element count and the element symbols in
model order. The `ints`, `reals` and `tensors` sections follow, each with an
entry count. The file ends with `END`. The evaluator selects the architecture
from two integer fields and checks the corresponding weights.

| Model | `state_l_max` | `message_layers` | Weight source |
|---|---:|---:|---|
| Earth | 0 | 0 | Published model |
| Mars | 4 | 0 | Published model |
| Moon | 0 | 2 | Published model |
| Titan | 4 | 2 | Training checkpoint |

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
and weights from `mobius.txt` at runtime. The enabled build retains other
potential types and uses FP64 arithmetic and cuBLAS for the Möbius evaluator.

You can also build with CMake after installing the adapter.

```bash
cmake -S runs/GPUMD -B runs/GPUMD/build-mobius \
  -DGPUMD_MOBIUS=ON -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build runs/GPUMD/build-mobius --target gpumd -j 4
```

Set `CMAKE_CUDA_ARCHITECTURES` to match your GPU.
With `GPUMD_MOBIUS` disabled, the native evaluator is not compiled.

### Single-precision evaluation

The evaluator defaults to FP64. Add `-DGPUMD_MOBIUS_FP32=ON` to the CMake
configure step to evaluate the model math in single precision, which is several
times faster on GPUs whose FP32 throughput far exceeds FP64:

```bash
cmake -S runs/GPUMD -B runs/GPUMD/build-mobius-fp32 \
  -DGPUMD_MOBIUS=ON -DGPUMD_MOBIUS_FP32=ON -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build runs/GPUMD/build-mobius-fp32 --target gpumd -j 4
```

The option is a compile-time switch, so FP64 and FP32 come from separate build
directories; the `makefile_mobius` route stays FP64. The startup line reports
the selected precision (`Möbius native CUDA: ... (single precision).` or
`... (double precision).`). What stays double in both builds:

- model-file parsing and tensor loading;
- position handling, edge geometry and neighbor construction;
- the ZBL per-edge arithmetic;
- the reductions into GPUMD's double outputs. Per-edge force and virial
  contributions are computed in the working precision and widened before
  accumulation, and the per-atom energy reduction accumulates in double.

Energies, forces and virials therefore differ from the FP64 build at FP32
round-off level; the published Earth, Mars and Moon checkpoints on a 128-atom
rattled Si cell agree with the FP64 build to within 3e-8 relative in total
energy, 4.1e-6 eV/Å in forces and 3.3e-6 eV in per-atom virial.

## Run a simulation

Place `model.xyz` and `run.in` beside the exported `mobius.txt`. For Earth
or Mars, use `runs/gpumd/earth/` or `runs/gpumd/mars/`. The example below
shows the layout for [Moon](../models/mobius-oam-moon/README.md).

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
tolerances are both `2e-9` for the native comparisons.

To run the FP32 integration checks as well, build a second executable with
`-DGPUMD_MOBIUS_FP32=ON` and export `RUNE_GPUMD_FP32_BINARY` alongside
`RUNE_GPUMD_BINARY`.
