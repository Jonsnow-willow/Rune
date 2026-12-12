"""Choose first-fit CUDA Graph capacities from sampled per-rank batch shapes."""

from __future__ import annotations

from collections.abc import Iterable
from numbers import Integral

import numpy as np

from .buckets import Bucket


def _best_split(rows, weights):
    """Find the single axis cut that saves the most allocated slots in a group."""
    count = len(rows)
    parent = count * rows.max(axis=0)
    best = (0.0, ())
    for axis in range(3):
        ordered = rows[rows[:, axis].argsort()]
        # Keep ties together. This also makes the plan independent of input order.
        cuts = np.flatnonzero(ordered[:-1, axis] != ordered[1:, axis]) + 1
        if not cuts.size:
            continue
        left = np.maximum.accumulate(ordered, axis=0)[cuts - 1]
        right = np.maximum.accumulate(ordered[::-1], axis=0)[count - cuts - 1]
        saved = parent - left * cuts[:, None] - right * (count - cuts[:, None])
        gain = (saved * weights).sum(axis=1)
        index = gain.argmax()
        if gain[index] > best[0]:
            cut = cuts[index]
            best = (gain[index], (ordered[:cut], ordered[cut:]))
    return best


def plan_buckets(
    shapes: Iterable[Bucket], *, max_buckets: int = 6
) -> tuple[Bucket, ...]:
    """Plan up to max_buckets shapes, including a final overflow bucket.

    Each observation counts once, including repeated batches. A bucket must fit
    all three coordinates together. Greedily split the observations to reduce
    the sum of fractional padding across atoms, radial edges and angular edges.
    The budget here excludes any slots the caller reserves for later growth.
    """
    if (
        not isinstance(max_buckets, Integral)
        or isinstance(max_buckets, bool)
        or max_buckets < 0
    ):
        raise ValueError("max_buckets must be a nonnegative integer.")
    if not max_buckets:
        return ()

    samples = []
    for shape in shapes:
        if len(shape) != 3 or any(
            not isinstance(x, Integral) or isinstance(x, bool) or x < 0 for x in shape
        ):
            raise ValueError(
                "Each batch shape must contain three nonnegative integers."
            )
        if min(shape) > 0:  # Empty edge sets always take the eager path.
            samples.append(shape)
    if not samples:
        return ()
    rows = np.asarray(samples, dtype=np.int64)

    # A single extreme observation can otherwise reserve a very large graph
    # for the entire run. Repeated large shapes remain eligible for capture.
    if len(rows) >= 3:
        second_largest = np.partition(rows, -2, axis=0)[-2]
        regular = rows[(rows <= 2 * second_largest).all(axis=1)]
        if len(regular):
            rows = regular

    weights = 1.0 / rows.sum(axis=0)
    # Add one synthetic joint upper bound with 20% headroom. Whichever group
    # contains it is the last bucket, even if no sampled batch needs that much.
    peak = rows.max(axis=0)
    rows = np.vstack((rows, peak + (peak + 4) // 5))
    rows[:, 0] += 1  # pack_graph_batch adds an atom even at exact capacity.
    alignment = np.array([8, 64, 64])
    rows = ((rows + alignment - 1) // alignment) * alignment

    groups = [rows]
    while len(groups) < max_buckets:
        choices = [_best_split(group, weights) for group in groups]
        index = max(range(len(groups)), key=lambda i: choices[i][0])
        _, children = choices[index]
        if not children:
            break
        groups[index : index + 1] = children

    # The collator picks the first fit. Prefer the cheapest compatible shape
    # even for groups whose atom and edge capacities are not jointly ordered.
    result = []
    for group in groups:
        atoms, radial, angular = group.max(axis=0).tolist()
        result.append((atoms - 1, radial, angular))
    return tuple(sorted(result, key=lambda b: (np.dot(b, weights), b)))
