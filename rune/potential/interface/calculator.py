import torch
from ase.calculators.calculator import (
    Calculator as ASECalculator,
    PropertyNotImplementedError,
    all_changes,
)
from ase.stress import full_3x3_to_voigt_6_stress

from ..plugin import load_model
from .batch import BatchBuilder


class Calculator(ASECalculator):
    """Single-structure inference with optional neighbor reuse and CUDA replay."""

    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    @torch.inference_mode(False)
    def __init__(
        self,
        artifact,
        device="cpu",
        compute_stress: bool = True,
        *,
        skin: float = 0.0,
        prefetch_forces: bool = False,
        cuda_graph: bool = False,
        triton: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        device = torch.device(device if device is not None else "cpu")
        if (cuda_graph or triton) and device.type != "cuda":
            raise ValueError("cuda_graph and triton require a CUDA device.")
        # A training checkpoint can include two Adam moment tensors per
        # parameter. Only the loaded model needs to go to the accelerator.
        self.model = load_model(artifact, device="cpu").to(device)
        self.model.eval()
        self.model.requires_grad_(False)
        parameter = next(self.model.parameters())
        self.device = parameter.device
        self.compute_stress = bool(compute_stress)
        self.prefetch_forces = bool(prefetch_forces)
        self.implemented_properties = ["energy", "free_energy", "forces"]
        if self.compute_stress:
            self.implemented_properties.append("stress")
        self.batch_builder = BatchBuilder(
            self.model.params, device=self.device, dtype=parameter.dtype, skin=skin
        )

        if triton:
            if not self.model.enable_triton_descriptors():
                raise ValueError(
                    "Triton inference requires a supported NVIDIA GPU, Triton, "
                    "FP32 or FP64 and deterministic algorithms disabled."
                )
            self.model.enable_triton_messages()
        self.triton_plan = self.model.triton_plan()
        self._graphs = None
        if cuda_graph:
            from .graph import InferenceGraphs

            self._graphs = InferenceGraphs(self.model)

    def reset(self):
        super().reset()
        # ASE may call reset during construction, before the model is loaded.
        if hasattr(self, "batch_builder"):
            self.batch_builder.neighbors.clear()
        if getattr(self, "_graphs", None) is not None:
            self._graphs.clear()

    # Even a frozen model differentiates its internal energies to compute forces.
    @torch.inference_mode(False)
    @torch.no_grad()
    def calculate(
        self,
        atoms=None,
        properties=None,
        system_changes=all_changes,
    ):
        properties = properties or ["energy"]
        super().calculate(atoms, properties, system_changes)
        self.results = {}
        atoms = atoms if atoms is not None else self.atoms
        if atoms is None:
            raise ValueError("Calculator requires an ASE Atoms object.")

        requested = set(properties)
        if "stress" in requested and not self.compute_stress:
            raise PropertyNotImplementedError(
                "Stress is disabled for this Calculator. "
                "Construct it with compute_stress=True for NPT or stress calculations."
            )
        # Forces and virial share the expensive energy derivative. Cache both
        # so sequential ASE calls on the same frame need no second backward.
        forces = self.prefetch_forces or bool(requested & {"forces", "stress"})
        volume = atoms.cell.volume if forces and self.compute_stress else 0.0
        virial = volume > 0
        if "stress" in requested and not virial:
            raise ValueError("Stress calculation requires a positive cell volume.")

        batch = self._build_batch(atoms, compute_forces=forces, compute_virial=virial)
        prediction = (
            self._graphs(batch) if self._graphs is not None else self.model(batch)
        )
        # Transfer only the real structure, with a single host synchronization.
        n = len(atoms)
        parts = [prediction["energy"][:1]]
        if forces:
            parts.append(prediction["forces"][:n].reshape(-1))
        if virial:
            parts.append(prediction["virial"][0])
        values = (torch.cat(parts) if forces else parts[0]).detach().cpu()
        energy = float(values[0])
        self.results = {"energy": energy, "free_energy": energy}
        if forces:
            # NumPy cannot expose PyTorch bfloat16 storage directly.
            array = (
                values.float() if values.dtype == torch.bfloat16 else values
            ).numpy()
            self.results["forces"] = array[1 : 1 + 3 * n].reshape(n, 3)
            if virial:
                stress = -array[-9:].reshape(3, 3) / volume
                self.results["stress"] = full_3x3_to_voigt_6_stress(stress)

    def _build_batch(
        self,
        atoms,
        *,
        compute_forces: bool = True,
        compute_virial: bool = False,
    ):
        return self.batch_builder.build(
            atoms,
            compute_forces=compute_forces,
            compute_virial=compute_virial,
            packed=True,
        )
