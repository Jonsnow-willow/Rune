"""Resolve optional training accelerators before constructing workers or DDP."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import ConcatDataset

from ..datasets.lazy_xyz import LazyDataset
from ..potential.layers import RMSNorm
from .cuda_graph import training_buckets
from .graph_overlap import OverlapGraphCache
from .triton_preflight import preflight, set_fusion


_MIB = 1 << 20


def _readonly_large_xyz(sources, data):
    # An ordinary writable training file is not known to be immutable. Do
    # not infer mapping safety merely from the extension or successful open.
    if not data["shuffle"] or not all(isinstance(s, LazyDataset) for s in sources):
        return False
    for path in {s.xyz_path for s in sources}:
        if not hasattr(os, "statvfs") or not hasattr(os, "ST_RDONLY"):
            return False
        try:
            if not os.statvfs(path).f_flag & os.ST_RDONLY:
                return False
        except OSError:
            return False
        if path.stat().st_size < data["lazy_threshold_mb"] * _MIB:
            return False
    return True


def _graph_bytes(bucket, params, itemsize, parameter_bytes, overlap):
    """Estimate a private capture pool, including force-training intermediates.

    Count per-edge coefficient rows and their gradients, basis and message
    workspaces, and per-atom activations. This is a planning heuristic, not
    an allocator limit. Keep separate headroom for eager work and AdamW.
    """
    atoms, radial, angular = bucket
    width = params["hidden_dim"]
    layers = params["message_layers"]
    order = params["state_l_max"]
    directions = params["angular_channels"] * (order * (order + 2) if order else 3)
    atom_work = (atoms + 1) * (32 * width + 8 * params["blocks"] * params["ffn_dim"])
    radial_work = radial * (
        4 * params["n_desc_radial"] * params["k_max_radial"] + 64
        + layers * (8 * params["message_dim"] + 3 * width + 3 * directions)
    )
    angular_work = angular * (
        4 * params["n_desc_angular"] * params["k_max_angular"]
        + 4 * params["n_desc_angular"] * params["l_max"] * (params["l_max"] + 2)
    )
    buffers = parameter_bytes * (3 if overlap else 2)
    return 64 * _MIB + buffers + itemsize * (atom_work + radial_work + angular_work)


def _available_budget(device):
    free, _ = torch.cuda.mem_get_info(device)
    # Reserve at least 1 GiB, and at least half of currently free memory.
    return max(0, min(free // 2, free - 1024 * _MIB))


def _common_failures(failures, context):
    if not context.is_distributed:
        return failures
    gathered = [None] * context.world_size
    dist.all_gather_object(gathered, failures)
    result = {}
    for rank, reasons in enumerate(gathered):
        for key, reason in reasons.items():
            result.setdefault(key, f"rank {rank}: {reason}")
    return result


def _use_overlap(model, config, context, *, enough):
    """Choose the reducer before planning graph memory and checking rank agreement."""
    runtime = config["runtime"]
    requested = runtime.get("ddp_graph_overlap")
    if not context.is_distributed or requested is False or not runtime.get("cuda_graph_buckets"):
        return False
    if runtime["gradient_accumulation_steps"] != 1:
        return False
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if not set(OverlapGraphCache.table_names) < trainable.keys():
        return False
    dtypes = {p.dtype for p in trainable.values()}
    if requested is True:
        return len(dtypes) == 1
    # In the OMat24 sweep small batches benefited across all four architectures.
    # At 32 structures per rank the extra work sometimes outweighed the gain.
    return (
        runtime.get("acceleration") == "auto" and enough and context.backend == "nccl"
        and config["data"]["batch_size"] <= 16
        and dtypes == {torch.float32} and all(p.requires_grad for p in model.parameters())
        and config["loss"]["forces"] > 0 and config["loss"]["virial"] > 0
    )


class AccelerationPlan:
    def __init__(self, model, plugin_identity, completed_epochs):
        self.model = model
        self.plugin = plugin_identity
        self.completed_epochs = completed_epochs
        self.buckets = ()
        self.estimates = {}
        self.declined = set()
        self.reasons = {}
        self.output = None
        self.report = {"decisions": self.reasons}

    def configure_data(self, dataset, config, context):
        runtime, data = config["runtime"], config["data"]
        self.mode = runtime.get("acceleration")
        self.auto = self.mode == "auto"
        self.overlap = False
        mobius = self.plugin.get("reference") == "rune.potential"
        local_size = math.ceil(len(dataset) / context.world_size)
        remaining = max(0, config["optimizer"]["epochs"] - self.completed_epochs)
        full_batches = (local_size // data["batch_size"]) * remaining
        sources = dataset.datasets if isinstance(dataset, ConcatDataset) else [dataset]
        self.report.update(
            mode=self.mode or "legacy", device=str(context.device), world_size=context.world_size,
            remaining_epochs=remaining, full_batches=full_batches,
            torch_version=str(torch.__version__),
        )
        enough = eligible = False
        if self.auto and remaining:
            if "balance_batches" not in data:
                data["balance_batches"] = (
                    mobius and context.is_distributed and data["batch_size"] > 1
                    and all(hasattr(s, "n_atoms_list") or hasattr(s, "data") for s in sources)
                )
            if "mmap_xyz" not in data:
                data["mmap_xyz"] = mobius and _readonly_large_xyz(sources, data)
                if not data["mmap_xyz"]:
                    self.reasons["mmap_xyz"] = "requires shuffled large lazy XYZ on a read-only mount"

            # Budget startup per potential capture. Explicit settings can
            # override amortization, never device or memory safeguards.
            per_bucket = 32 * (1 + int(bool(getattr(self.model, "message_layers", 0))))
            enough = full_batches >= per_bucket * runtime["cuda_graph_max_buckets"]
            self.report["startup_batch_threshold"] = per_bucket * runtime["cuda_graph_max_buckets"]
            if not enough:
                self.reasons["startup"] = "few full batches per requested bucket"
            eligible = (
                mobius and context.device.type == "cuda" and torch.version.hip is None
                and not torch.are_deterministic_algorithms_enabled()
            )
            runtime.setdefault("cuda_graph_buckets", "auto" if enough else [])
        if remaining and self.mode != "off":
            self.overlap = _use_overlap(self.model, config, context, enough=enough)
        if context.is_distributed:
            # Off, legacy and completed ranks must enter the same first collective.
            # Otherwise a peer may wait forever in preflight or graph calibration.
            layout = tuple(
                (name, tuple(p.shape), p.dtype, p.requires_grad)
                for name, p in self.model.named_parameters()
            )
            settings = (
                self.mode, self.completed_epochs, remaining, self.plugin.get("reference"),
                len(dataset), data["batch_size"], data.get("balance_batches"),
                data.get("test_file") is not None, runtime["progress_log_interval"],
                data["shuffle"], runtime["seed"], runtime.get("cuda_graph_buckets"),
                runtime["cuda_graph_max_buckets"], runtime["cuda_graph_sample_size"],
                runtime["gradient_accumulation_steps"], runtime.get("triton_messages"),
                runtime.get("triton_descriptors"), self.overlap, enough,
                runtime["compute_descriptor_scaler_once"], runtime["descriptor_scaler_max_batches"],
                config["loss"], layout,
            )
            gathered = [None] * context.world_size
            dist.all_gather_object(gathered, (settings, eligible))
            if any(other != settings for other, _ in gathered):
                raise ValueError("Ranks disagree on data, loss, parameter layout or acceleration settings.")
            eligible = all(allowed for _, allowed in gathered)
        if self.mode == "off" or not remaining:
            self.report.update(balance_batches=False, mmap_xyz=False)
            if mobius:
                set_fusion(self.model, messages=False, descriptors=False)
            return ()
        if self.auto:
            if eligible:
                self._preflight(config, context, enough)
            else:
                self.overlap = False
                self.reasons["device"] = "requires NVIDIA Möbius with deterministic mode off on all ranks"
                if mobius:
                    set_fusion(self.model, messages=False, descriptors=False)
                runtime["cuda_graph_buckets"] = []
                runtime.update(triton_messages=False, triton_descriptors=False)
        else:
            # Preserve the explicit switches of existing configurations.
            for target in ("messages", "descriptors"):
                if runtime.get(f"triton_{target}", False):
                    enable = getattr(self.model, f"enable_triton_{target}", None)
                    active = callable(enable) and enable()
                    if context.is_main_process:
                        print(
                            f"Triton {target} enabled." if active else
                            f"Triton {target} unavailable for this device or model. Using PyTorch."
                        )
        buckets = training_buckets(runtime, context, self.plugin)
        if runtime.get("cuda_graph_buckets") and not buckets:
            self.reasons["graphs"] = "requires CUDA Möbius with gradient accumulation 1"
        self.report.update(
            balance_batches=bool(data.get("balance_batches") and context.is_distributed),
            mmap_xyz=bool(data.get("mmap_xyz") and any(isinstance(s, LazyDataset) for s in sources)),
        )
        return buckets

    def _preflight(self, config, context, enough):
        runtime = config["runtime"]
        requested = {
            "descriptors": runtime.get("triton_descriptors", enough),
            "messages": runtime.get("triton_messages", enough and bool(self.model.message_layers)),
        }
        failed = preflight(self.model, **requested, loss=config["loss"])
        failed = _common_failures(failed, context)
        self.reasons.update(failed)
        enabled = {name: flag and name not in failed for name, flag in requested.items()}
        if context.is_distributed and failed:
            # Fallback can change the kernels used by the surviving family.
            failed = _common_failures(
                preflight(self.model, **enabled, loss=config["loss"]), context
            )
            self.reasons.update(failed)
            for key in failed:
                enabled[key] = False
            set_fusion(self.model, **enabled)
        for name, value in enabled.items():
            runtime[f"triton_{name}"] = value

    def configure_buckets(self, buckets, model_params, context):
        if not self.auto or not buckets:
            self.buckets = tuple(buckets)
            return self.buckets
        budget = torch.tensor(_available_budget(context.device), device=context.device)
        context.all_reduce_min(budget)
        remaining = int(budget.item())
        self.report["graph_budget_bytes"] = remaining
        params = tuple(self.model.parameters())
        parameter_bytes = sum(p.numel() * p.element_size() for p in params)
        for bucket in buckets:
            estimate = _graph_bytes(
                bucket, model_params, params[0].element_size(), parameter_bytes, self.overlap
            )
            if estimate <= remaining and bucket not in self.estimates:
                self.estimates[bucket] = estimate
                remaining -= estimate
        self.buckets = tuple(self.estimates)
        self.report["estimated_graph_bytes"] = sum(self.estimates.values())
        if len(self.buckets) < len(buckets):
            self.reasons["graphs"] = f"kept {len(self.buckets)}/{len(buckets)} within memory budget"
        return self.buckets

    def can_capture(self, bucket, device):
        """Recheck only on first use. Other jobs may have consumed headroom."""
        if bucket in self.declined:
            return False
        if self.auto and self.estimates[bucket] > _available_budget(device):
            self.declined.add(bucket)
            print(f"Skipping CUDA Graph {bucket} due to reduced free memory. Using eager training.")
            return False
        return True

    def record(self, path, loader, context, overlap):
        if not context.is_main_process or self.mode is None or not self.report["remaining_epochs"]:
            return
        model = self.model
        blocks = model.message_blocks if self.plugin.get("reference") == "rune.potential" else ()
        angular = any(getattr(b, "fuse_angular", False) for b in blocks)
        descriptor = getattr(getattr(model, "descriptor", None), "angular", None)
        self.report.update(
            buckets=self.buckets, pin_memory=loader.pin_memory,
            pread_xyz=any(
                getattr(d, "pread_xyz", False)
                for d in getattr(loader.dataset, "datasets", [loader.dataset])
            ),
            compact_edges=bool(self.buckets and all(
                getattr(d, "compact_edges", False)
                for d in getattr(loader.dataset, "datasets", [loader.dataset])
            )),
            triton_descriptors=getattr(descriptor, "fused", False),
            triton_messages=any(b.fuse_scalar or b.fuse_angular for b in blocks),
            scalar_messages=any(getattr(b, "fuse_scalar", False) for b in blocks),
            vector_messages=angular and not model.uses_angular_state,
            angular_transport=angular and model.uses_angular_state,
            rms_norm=any(isinstance(m, RMSNorm) and m.fused for m in model.modules()),
            reducer="split" if overlap else ("native" if context.is_distributed else "single"),
        )
        self.output = Path(path) / "logs" / "acceleration.json"
        self._write()
        print(f"Training acceleration: {json.dumps(self.report)}")

    def record_epoch(self, epoch, replays, batches, cached):
        if self.output is None:
            return
        self.report["last_epoch"] = dict(
            epoch=epoch, replays=replays, eager=batches - replays, cached=cached,
            declined_on_rank_zero=sorted(self.declined),
        )
        self._write()

    def _write(self):
        temp = self.output.with_suffix(".tmp")
        temp.write_text(json.dumps(self.report, indent=2) + "\n")
        temp.replace(self.output)
