"""Calibrate graph capacities before starting DataLoader workers."""

from __future__ import annotations

import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch.distributed as dist
from torch.utils.data import ConcatDataset

from .auto_buckets import plan_buckets
from .balanced import balance_indices
from .lazy_xyz import LazyDataset


def _close_readers(dataset):
    # Forked workers must not share an open XYZ file's seek position.
    if isinstance(dataset, ConcatDataset):
        for child in dataset.datasets:
            _close_readers(child)
    elif isinstance(dataset, LazyDataset):
        dataset.close()


def _read_counts(dataset, indices):
    counts = np.empty((len(indices), 3), dtype=np.int64)
    try:
        for pos in sorted(range(len(indices)), key=indices.__getitem__):
            item = dataset[indices[pos]]
            counts[pos] = (
                item["n_atoms"],
                int((item["radial_neighbors"] != -1).sum()),
                int((item["angular_neighbors"] != -1).sum()),
            )
    finally:
        _close_readers(dataset)
    return counts


def _gather_counts(dataset, indices, context):
    """Every rank participates once, including empty shards and failed reads."""
    world = context.world_size
    try:
        local = _read_counts(dataset, indices[context.rank :: world])
    except Exception as exc:
        local = f"rank {context.rank}: {type(exc).__name__}: {exc}"
    # The payload is just three integers per sampled frame. all_gather_object
    # also works with NCCL builds that do not implement gather.
    shards = [None] * world
    dist.all_gather_object(shards, local)
    if context.is_main_process:
        counts = np.empty((len(indices), 3), dtype=np.int64)
        for rank, shard in enumerate(shards):
            if isinstance(shard, str):
                raise RuntimeError(shard)
            counts[rank::world] = shard
        return counts


def _shapes(dataset, settings, read_counts=_read_counts):
    """Sample a bounded number of frames, then rebatch their counts in memory."""
    size = len(dataset)
    world = settings["world_size"]
    width = world * settings["batch_size"]
    count = min(size, settings["sample_size"])
    rng = random.Random(settings["seed"])
    sequential = not settings["shuffle"] and count >= width
    if sequential:
        starts = rng.sample(range(0, size - width + 1, width), count // width)
        indices = [i for start in starts for i in range(start, start + width)]
    else:
        indices = rng.sample(range(size), count)

    counts = read_counts(dataset, indices)
    rows = []
    pool = range(len(counts))
    # Simulate at least 1024 local batches when shuffling. Sampling with
    # replacement is only needed if a global batch exceeds the sample pool.
    steps = len(counts) // width if sequential else max(1, (1024 + world - 1) // world)
    for step in range(steps):
        if sequential:
            ids = list(range(step * width, (step + 1) * width))
        elif len(pool) >= width:
            ids = rng.sample(pool, width)
        else:
            ids = rng.choices(pool, k=width)
        if world > 1 and settings["balance_batches"]:
            groups = balance_indices(ids, counts[ids, 0], world)
        else:
            groups = np.reshape(ids, (-1, world)).T
        rows.extend(counts[groups].sum(axis=1))
    return np.asarray(rows), len(counts)


def _calibrate(
    path, config, params, dataset, files, world_size, *, read_counts=_read_counts
):
    data, runtime = config["data"], config["runtime"]
    if not isinstance(files, list):
        files = [files]
    settings = {
        "version": 1,
        "files": [
            [str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns] for p in files
        ],
        "frames": len(dataset),
        "world_size": world_size,
        "seed": runtime["seed"],
        "max_buckets": runtime["cuda_graph_max_buckets"],
        "sample_size": runtime["cuda_graph_sample_size"],
        **{
            key: data.get(key)
            for key in (
                "train_repeats",
                "max_train_frames",
                "frame_stride",
                "batch_size",
                "shuffle",
                "balance_batches",
                "data_format",
            )
        },
        **{
            key: params[key]
            for key in (
                "rcut_radial",
                "rcut_angular",
                "max_neighbors_radial",
                "max_neighbors_angular",
            )
        },
    }
    output = Path(path) / "logs" / "cuda_graph_buckets.json"
    if runtime.get("resume") and output.is_file():
        try:
            cached = json.loads(output.read_text())
        except json.JSONDecodeError:
            cached = None
        if isinstance(cached, dict) and cached.get("settings") == settings:
            plan = cached.get("buckets")
            if (
                isinstance(plan, list)
                and len(plan) <= settings["max_buckets"]
                and all(
                    isinstance(b, list)
                    and len(b) == 3
                    and all(type(x) is int and x > 0 for x in b)
                    for b in plan
                )
            ):
                print(f"Reusing CUDA Graph buckets from {output}")
                return tuple(map(tuple, plan))

    start = perf_counter()
    shapes, sampled = _shapes(dataset, settings, read_counts)
    plan = plan_buckets(shapes, max_buckets=settings["max_buckets"])
    record = dict(
        settings=settings,
        sampled_frames=sampled,
        local_batches=len(shapes),
        buckets=plan,
        seconds=perf_counter() - start,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2) + "\n")
    temp.replace(output)
    print(
        f"CUDA Graph buckets from {sampled} frames in {record['seconds']:.2f}s: {plan}"
    )
    return plan


def automatic_buckets(path, config, params, dataset, files, context):
    if context is None or not context.is_distributed:
        return _calibrate(path, config, params, dataset, files, 1)

    def broadcast(value=None):
        message = [value]
        dist.broadcast_object_list(message, src=0, device=context.device)
        return message[0]

    def parallel_read(dataset, indices):
        broadcast({"indices": indices})
        return _gather_counts(dataset, indices, context)

    # A cache hit or a setup error needs only the final broadcast. On a miss
    # the master first sends the original sample order, then collects counts.
    if context.is_main_process:
        try:
            result = _calibrate(
                path,
                config,
                params,
                dataset,
                files,
                context.world_size,
                read_counts=parallel_read,
            )
        except Exception as exc:
            result = f"{type(exc).__name__}: {exc}"
        broadcast(result)
    else:
        result = broadcast()
        if isinstance(result, dict):
            _gather_counts(dataset, result["indices"], context)
            result = broadcast()
    if isinstance(result, str):
        raise RuntimeError(f"CUDA Graph calibration failed: {result}")
    return result
