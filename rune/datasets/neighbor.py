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


def _check_capacity(counts, limit):
    overflow = np.flatnonzero(counts > limit)
    if overflow.size:
        raise ValueError(
            f"Neighbor count {counts[overflow[0]]} exceeds max_neighbors={limit}. "
            "Increase max_neighbors_radial/max_neighbors_angular."
        )


def _compact_edges(tiles, n_atoms, limits):
    """Collect directed edges without allocating a dense table per structure."""
    counts = np.zeros((2, n_atoms), dtype=np.int64)
    chunks = ([], [])
    for kind, rows, cols, shifts in tiles:
        if not rows.size:
            continue
        counts[kind] += np.bincount(rows, minlength=n_atoms)
        if (counts[kind] <= limits[kind]).all():
            chunks[kind].append((np.stack((rows, cols)), shifts.astype(np.float32)))

    result = []
    for kind, parts in enumerate(chunks):
        _check_capacity(counts[kind], limits[kind])
        if not parts:
            edges = np.empty((2, 0), dtype=np.int64)
            shifts = np.empty((0, 3), dtype=np.float32)
        elif len(parts) == 1:
            edges, shifts = parts[0]
        else:
            edges = np.concatenate([p[0] for p in parts], axis=1)
            shifts = np.concatenate([p[1] for p in parts])
            # Image tiles can revisit a center. Preserve image and neighbor
            # order within each row, exactly as in the dense table.
            order = np.argsort(edges[0], kind="stable")
            edges, shifts = edges[:, order], shifts[order]
        result.extend((edges, shifts))
    return tuple(result)


def build_neighbor_list(
    positions,
    cell,
    pbc,
    cutoff_radial,
    cutoff_angular,
    max_neighbors_radial,
    max_neighbors_angular,
    *,
    compact=False,
):
    positions = np.asarray(positions, dtype=np.float64)
    cell = np.asarray(cell, dtype=np.float64)
    pbc = np.asarray(pbc, dtype=bool)
    n_atoms = positions.shape[0]

    if positions.shape != (n_atoms, 3):
        raise ValueError(f"positions should have shape (N, 3), got {positions.shape}.")
    if cell.shape != (3, 3):
        raise ValueError(f"cell should have shape (3, 3), got {cell.shape}.")

    limits = (max_neighbors_radial, max_neighbors_angular)
    tiles = _edge_tiles(positions, cell, pbc, cutoff_radial, cutoff_angular)
    if compact:
        return _compact_edges(tiles, n_atoms, limits)
    tables = tuple(_empty_table(n_atoms, limit) for limit in limits)
    for kind, rows, cols, shifts in tiles:
        _append_edges(tables[kind], rows, cols, shifts)
    for (_, _, counts), limit in zip(tables, limits):
        _check_capacity(counts, limit)
    return tables[0][:2] + tables[1][:2]


def _edge_tiles(positions, cell, pbc, cutoff_radial, cutoff_angular):
    n_atoms = len(positions)
    if n_atoms == 0:
        return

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
            for kind, cutoff_sq in enumerate((cutoff_radial_sq, cutoff_angular_sq)):
                selected = np.flatnonzero(dist2 < cutoff_sq)
                rows = selected // (images.size * n_atoms)
                cols = selected % n_atoms
                offsets = delta.reshape(-1, 3).take(selected, axis=0)
                offsets -= base.reshape(-1, 3).take(rows * n_atoms + cols, axis=0)
                yield kind, rows + start, cols, offsets
