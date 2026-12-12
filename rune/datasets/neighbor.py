from math import prod

import numpy as np
from ase.geometry import complete_cell


# Limit the size of each [center, image, neighbor] tile. A float64 vector
# field of this size takes 3 MiB. One full neighbor row is the minimum tile.
_PAIR_BUDGET = 128 * 1024


def _cell_thickness(cell):
    normals = np.cross(cell[[1, 2, 0]], cell[[2, 0, 1]])
    volume = abs(np.dot(cell[0], normals[0]))
    area_a, area_b, area_c = map(np.linalg.norm, normals)
    if area_a < 1.0e-12 or area_b < 1.0e-12 or area_c < 1.0e-12:
        raise ValueError(
            "Degenerate cell is not supported for periodic neighbor construction."
        )
    return volume / np.array([area_a, area_b, area_c], dtype=np.float64)


def _empty_table(n_atoms, max_neighbors):
    nbr = np.full((n_atoms, max_neighbors), -1, dtype=np.int64)
    offsets = np.zeros((n_atoms, max_neighbors, 3), dtype=np.float32)
    return nbr, offsets, np.zeros(n_atoms, dtype=np.int64)


def _append_edges(table, rows, cols, shifts):
    if not rows.size:
        return
    nbr, offsets, counts = table
    added = np.bincount(rows, minlength=counts.size)
    counts += added
    if (counts > nbr.shape[1]).any():
        # Finish counting all images before reporting the first overflowing atom.
        return
    # Within each sorted run, map its end to the new row length. This also
    # accounts for neighbors already written by earlier image tiles.
    slots = np.arange(rows.size) + (counts - added.cumsum())[rows]
    nbr[rows, slots] = cols
    offsets[rows, slots] = shifts


def _check_capacity(table):
    nbr, _, counts = table
    overflow = np.flatnonzero(counts > nbr.shape[1])
    if overflow.size:
        raise ValueError(
            f"Neighbor count {counts[overflow[0]]} exceeds max_neighbors={nbr.shape[1]}. "
            "Increase max_neighbors_radial/max_neighbors_angular."
        )


def build_neighbor_list(
    positions,
    cell,
    pbc,
    cutoff_radial,
    cutoff_angular,
    max_neighbors_radial,
    max_neighbors_angular,
):
    positions = np.asarray(positions, dtype=np.float64)
    cell = np.asarray(cell, dtype=np.float64)
    pbc = np.asarray(pbc, dtype=bool)
    n_atoms = positions.shape[0]

    if positions.shape != (n_atoms, 3):
        raise ValueError(f"positions should have shape (N, 3), got {positions.shape}.")
    if cell.shape != (3, 3):
        raise ValueError(f"cell should have shape (3, 3), got {cell.shape}.")

    radial = _empty_table(n_atoms, max_neighbors_radial)
    angular = _empty_table(n_atoms, max_neighbors_angular)
    if n_atoms == 0:
        return radial[:2] + angular[:2]

    rc_max = max(float(cutoff_radial), float(cutoff_angular))
    if not pbc.any():
        cell = np.eye(3, dtype=np.float64)
    else:
        for axis in np.flatnonzero(pbc):
            if np.linalg.norm(cell[axis]) < 1.0e-12:
                raise ValueError(f"Periodic cell vector {axis} has zero length.")
        cell = np.asarray(complete_cell(cell), dtype=np.float64)
    thickness = _cell_thickness(cell)
    num_cells = np.ones(3, dtype=np.int64)
    for d in range(3):
        if pbc[d]:
            num_cells[d] = max(1, int(np.ceil(2.0 * rc_max / thickness[d])))

    expanded_cell = cell * num_cells[:, None]
    inv_expanded_cell = np.linalg.inv(expanded_cell)

    cutoff_radial_sq = float(cutoff_radial) ** 2
    cutoff_angular_sq = float(cutoff_angular) ** 2
    n_images = prod(num_cells.tolist())
    center_step = min(n_atoms, max(1, _PAIR_BUDGET // n_atoms))
    image_step = max(1, _PAIR_BUDGET // (center_step * n_atoms))
    for start in range(0, n_atoms, center_step):
        centers = positions[start : start + center_step]
        base = positions[None, :, :] - centers[:, None, :]
        for first in range(0, n_images, image_step):
            # C order matches product(range(a), range(b), range(c)).
            images = np.arange(first, min(first + image_step, n_images))
            ia, ib, ic = np.unravel_index(images, num_cells)
            shifts = (
                ia[:, None] * cell[0] + ib[:, None] * cell[1] + ic[:, None] * cell[2]
            )
            # Keep the original (n_atoms, 3) matrix dimensions. Flattening
            # images into a larger GEMM can change rounding at the cutoff.
            delta = base[:, None] + shifts[None, :, None]
            frac = delta @ inv_expanded_cell
            if pbc.all():
                frac -= np.rint(frac)
            else:
                for axis in np.flatnonzero(pbc):
                    frac[..., axis] -= np.rint(frac[..., axis])
            np.matmul(frac, expanded_cell, out=delta)
            dist2 = np.einsum("...k,...k->...", delta, delta)
            if first == 0:
                diag = np.arange(len(centers))
                dist2[diag, 0, start + diag] = np.inf

            # Flat indices visit each center's images and then atoms in order.
            for table, cutoff_sq in (
                (radial, cutoff_radial_sq),
                (angular, cutoff_angular_sq),
            ):
                selected = np.flatnonzero(dist2 < cutoff_sq)
                rows = selected // (images.size * n_atoms)
                cols = selected % n_atoms
                offsets = delta.reshape(-1, 3).take(selected, axis=0)
                offsets -= base.reshape(-1, 3).take(rows * n_atoms + cols, axis=0)
                _append_edges(table, rows + start, cols, offsets)

    _check_capacity(radial)
    _check_capacity(angular)
    return radial[:2] + angular[:2]
