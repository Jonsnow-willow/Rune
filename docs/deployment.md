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
    model = load_model(f"models/mobius-{name}/model.pt", device="cpu")
    export_model(model, f"runs/gpumd/{name}/mobius.txt")
PY
```

Earth, Mars and Moon all export as schema 3. For example, Moon has
`state_l_max = 0` and `message_layers = 2`. The exporter writes schema 4
only when both values are positive. For an older schema 3 export with both
values positive, use the adapter version that produced it.

## Compile GPUMD with Möbius

Use a separate GPUMD checkout and install the adapter sources. The integration
targets official revision `fd805e1b01f31138039b64d6b3342a31cd8649aa`:

```bash
git clone --no-checkout https://github.com/brucefan1983/GPUMD.git runs/GPUMD
git -C runs/GPUMD checkout fd805e1b01f31138039b64d6b3342a31cd8649aa
python -m rune.potential.install_gpumd runs/GPUMD
```

The installer copies the native sources from `rune/potential/src/` into this
checkout and adds registration and build hooks. It does not compile GPUMD.
Build the executable yourself with a CUDA toolchain suitable for the selected
GPUMD revision and deployment GPU:

```bash
make -C runs/GPUMD/src -f makefile_mobius gpumd
```

All Möbius variants use the same evaluator. It reads model dimensions
and weights from `mobius.txt` at runtime. The enabled build retains other
potential types and uses FP64 arithmetic and cuBLAS for the Möbius evaluator.

Alternatively, after installing the adapter sources, build with CMake:

```bash
cmake -S runs/GPUMD -B runs/GPUMD/build-mobius \
  -DGPUMD_MOBIUS=ON -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build runs/GPUMD/build-mobius --target gpumd -j 4
```

Architecture `80` selects the A100; select the architecture of your GPU.
With `GPUMD_MOBIUS` disabled, the native evaluator is not compiled.

## Run a simulation

Place `model.xyz` and `run.in` beside the exported `mobius.txt`. For Earth
or Mars, use `runs/gpumd/earth/` or `runs/gpumd/mars/`. The example below
shows the layout for [Moon](../models/mobius-moon/README.md).

```text
runs/gpumd/moon/
├── mobius.txt
├── model.xyz
└── run.in
```

All three models use the same line in `run.in`.

```text
potential mobius.txt
```

Complete the other GPUMD inputs for your system, ensemble, temperature, time
step, and requested outputs, then run the built executable in that simulation
directory. The evaluator calculates atomic energies, conservative forces, and
virials, including periodic images in small cells and the configured ZBL term.

The evaluator requires a potential for the full system and reports an error
if a neighbor count exceeds the configured limit.

Only Earth supports heat current and HNEMD among these three models.
The GPUMD commands `compute_hac`, `compute_hnemd`, `compute_hnemdec`,
`compute_shc` and `compute ... jp` require both `state_l_max = 0` and
`message_layers = 0`. Mars has angular states and Moon has message layers.
