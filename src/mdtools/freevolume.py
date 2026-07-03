"""Free-volume / cavity analysis of amorphous pharmaceutical solids.

Free volume is the mechanistic bridge between *density* (or applied pressure) and
*mobility* in a glass. The classic picture (Cohen-Turnbull, Doolittle): molecular
motion requires a neighbouring void large enough to move into, so relaxation slows
as free volume is squeezed out. Densifying a glass -- by slower cooling, by ageing,
or by the pressure treatment this project targets in Phase 5 -- removes accessible
voids and narrows the local specific-volume distribution. Quantifying that void
budget is therefore how we will *see* pressure-driven relaxation structurally,
before (or without) waiting for the intractably slow dynamics.

Two complementary, deliberately different observables are provided:

* :func:`voronoi_cell_volumes` -- the **local specific volume per molecule**, the
  Voronoi cell of each molecular centre of mass. This is a partition of the box
  (cells tile it exactly, so the volumes sum to the box volume), giving the mean
  molecular volume and, more usefully, the *width* of its distribution. A denser,
  more-relaxed glass has a smaller mean cell and a narrower, less right-skewed
  distribution (fewer anomalously large loosely-packed cells).

* :func:`grid_probe_cavities` -- a **PALS-analogue accessible-void analysis**
  (positron-annihilation lifetime spectroscopy probes exactly these nm-scale
  holes). A finite spherical probe of radius ``r_probe`` is rolled through the
  atomic van-der-Waals surface on a periodic grid; grid points the probe centre
  can occupy without overlapping any atom are "cavity", and connected cavity
  points (with periodic wrap-around) are individual holes. Reports the cavity
  volume fraction, the number of distinct holes, and their sizes -- the free-volume
  budget that Cohen-Turnbull mobility depends on.

Units: distances Angstrom, volumes Angstrom^3, unless a name says otherwise.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

# van-der-Waals radii (Angstrom), Bondi 1964. Sorbitol needs only H/C/O; N and
# the halogens in MACE-OFF's element set are included so the same probe analysis
# works unchanged on other pharma glasses.
DEFAULT_VDW_RADII: dict[str, float] = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "Cl": 1.75,
    "Br": 1.85,
    "I": 1.98,
}


def voronoi_cell_volumes(atoms, atoms_per_mol: int) -> dict:
    """Per-molecule Voronoi cell volume of the molecular centres of mass.

    The Voronoi cell of a molecule's COM is the region of space closer to that
    molecule than to any other -- its **local specific volume**. Because the cells
    tessellate the periodic box, they sum *exactly* to the box volume (this is the
    built-in sanity check). Physics: as a glass densifies (slower quench, ageing,
    pressure), the mean cell shrinks and, more diagnostically, the distribution
    narrows -- the loosely-packed, large-cell tail that carries most of the mobile
    free volume is the first thing to disappear. ``std`` is therefore often a
    sharper densification signal than ``mean``.

    Parameters
    ----------
    atoms : ase.Atoms
        One frame. Must carry a periodic cell (set ``atoms.pbc=True`` for xyz).
    atoms_per_mol : int
        Contiguous block size (sorbitol: 26).

    Returns
    -------
    dict with keys (all volumes in Angstrom^3):
        ``cell_volumes_A3`` : (n_mol,) per-molecule Voronoi volumes
        ``mean``, ``std``, ``total`` : summary stats of the above
        ``box_volume`` : the box volume (should equal ``total`` to ~1e-4)
    """
    import freud

    from . import trajutils as tu

    box = tu.ase_to_freud_box(atoms)
    coms = tu.molecular_com(atoms, atoms_per_mol, wrap=True)
    pts = box.wrap(np.asarray(coms, dtype=np.float32))

    vor = freud.locality.Voronoi()
    vor.compute((box, pts))
    vols = np.asarray(vor.volumes, dtype=float)

    return {
        "cell_volumes_A3": vols,
        "mean": float(vols.mean()),
        "std": float(vols.std()),
        "total": float(vols.sum()),
        "box_volume": float(box.volume),
    }


def grid_probe_cavities(
    atoms,
    r_probe: float = 1.2,
    grid_spacing: float = 0.3,
    vdw_radii: Optional[dict[str, float]] = None,
) -> dict:
    """PALS-analogue accessible-cavity analysis on a periodic grid.

    A spherical probe of radius ``r_probe`` (1.2 A ~ a positronium / small-probe
    size) is placed on every node of a regular 3D grid spanning the (orthorhombic)
    cell. A node is **cavity** if the probe centred there overlaps no atom, i.e. it
    is farther than ``vdw_radius(atom) + r_probe`` from *every* atom under the
    minimum-image convention. Connected cavity nodes -- with periodic wrap-around
    across all three pairs of faces -- form one hole. This is the free-volume
    budget of Cohen-Turnbull/Doolittle theory: a denser, more-relaxed glass (or one
    compressed by pressure) has a smaller cavity fraction, fewer and smaller holes.

    The result is grid-resolution-limited and monotonic-but-not-absolute in
    ``r_probe`` (bigger probe -> less accessible volume); the parameters used are
    returned so a comparison is only ever made at fixed settings.

    Parameters
    ----------
    atoms : ase.Atoms
        One frame with a periodic cell. Assumes an (approximately) orthorhombic
        cell -- our NPT boxes are cubic/orthorhombic; a strongly triclinic cell
        would need a fractional-coordinate grid (not implemented).
    r_probe : float
        Probe sphere radius, Angstrom.
    grid_spacing : float
        Target node spacing, Angstrom (actual spacing is rounded to fit the box).
    vdw_radii : dict, optional
        Element -> vdW radius (Angstrom). Defaults to :data:`DEFAULT_VDW_RADII`.

    Returns
    -------
    dict:
        ``cavity_fraction`` : accessible-void volume / box volume (dimensionless)
        ``n_cavities`` : number of distinct (periodic-connected) holes
        ``cavity_sizes_A3`` : (n_cavities,) per-hole volumes, descending
        ``largest_A3`` : volume of the largest hole
        ``r_probe``, ``grid_spacing_used``, ``vdw_radii``, ``grid_shape``,
        ``cell_lengths_A`` : reproducibility record
    """
    from scipy import ndimage

    if vdw_radii is None:
        vdw_radii = DEFAULT_VDW_RADII

    cell = np.asarray(atoms.cell, dtype=float)
    # Orthorhombic assumption: use the diagonal (box edge lengths).
    L = np.array([cell[0, 0], cell[1, 1], cell[2, 2]], dtype=float)
    if not np.allclose(cell - np.diag(np.diag(cell)), 0.0, atol=1e-6):
        # Fall back to per-axis norms; still assumes axis-aligned edges.
        L = np.linalg.norm(cell, axis=1)

    # Grid dimensions: at least 1 node per axis, spacing rounded to fit exactly.
    n = np.maximum(np.round(L / grid_spacing).astype(int), 1)
    nx, ny, nz = int(n[0]), int(n[1]), int(n[2])
    # Node centres at (i + 0.5) * (L/n) so grid is periodic (no duplicated edge).
    step = L / n
    gx = (np.arange(nx) + 0.5) * step[0]
    gy = (np.arange(ny) + 0.5) * step[1]
    gz = (np.arange(nz) + 0.5) * step[2]

    pos = np.asarray(atoms.get_positions(), dtype=float)
    symbols = atoms.get_chemical_symbols()
    try:
        atom_r = np.array([vdw_radii[s] for s in symbols], dtype=float)
    except KeyError as e:
        raise KeyError(f"no vdW radius for element {e}; pass vdw_radii") from e
    # Cutoff^2 per atom: a node is occupied if within (r_atom + r_probe) of it.
    cut2 = (atom_r + r_probe) ** 2  # (natoms,)

    # cavity mask, C-order (nx, ny, nz); True = accessible void.
    cavity = np.ones((nx, ny, nz), dtype=bool)

    # Iterate over grid x-slabs (chunking) to bound memory: for each slab we test
    # (nslab*ny*nz) nodes vs all atoms with the minimum-image convention.
    # Choose slab width so the working array stays ~<50 MB of float64.
    natoms = pos.shape[0]
    nyz = ny * nz
    max_elems = 6_000_000  # ~ nodes_in_slab * natoms
    slab = max(1, int(max_elems // max(natoms * nyz, 1)))

    ax = pos[:, 0]
    ay = pos[:, 1]
    az = pos[:, 2]

    for i0 in range(0, nx, slab):
        i1 = min(i0 + slab, nx)
        xs = gx[i0:i1]  # (ns,)
        # Node coords for this slab: (ns, ny, nz)
        NX, NY, NZ = np.meshgrid(xs, gy, gz, indexing="ij")
        node = np.stack([NX.ravel(), NY.ravel(), NZ.ravel()], axis=1)  # (M,3)
        M = node.shape[0]
        occupied = np.zeros(M, dtype=bool)
        # Chunk atoms so (M x achunk) fits; but M is already bounded by slab.
        achunk = max(1, int(max_elems // max(M, 1)))
        for a0 in range(0, natoms, achunk):
            a1 = min(a0 + achunk, natoms)
            dx = node[:, 0:1] - ax[a0:a1][None, :]
            dy = node[:, 1:2] - ay[a0:a1][None, :]
            dz = node[:, 2:3] - az[a0:a1][None, :]
            # minimum image
            dx -= L[0] * np.round(dx / L[0])
            dy -= L[1] * np.round(dy / L[1])
            dz -= L[2] * np.round(dz / L[2])
            d2 = dx * dx + dy * dy + dz * dz  # (M, achunk)
            hit = (d2 < cut2[a0:a1][None, :]).any(axis=1)
            occupied |= hit
            if occupied.all():
                break
        slab_cavity = (~occupied).reshape(i1 - i0, ny, nz)
        cavity[i0:i1] = slab_cavity

    # Label connected cavity clusters (6-connectivity), then merge clusters that
    # touch across each periodic face so a hole wrapping the boundary counts once.
    labels, nlab = ndimage.label(cavity)
    if nlab == 0:
        cell_vol = float(np.prod(step) * nx * ny * nz)
        return {
            "cavity_fraction": 0.0,
            "n_cavities": 0,
            "cavity_sizes_A3": np.array([], dtype=float),
            "largest_A3": 0.0,
            "r_probe": float(r_probe),
            "grid_spacing_used": tuple(float(s) for s in step),
            "vdw_radii": dict(vdw_radii),
            "grid_shape": (nx, ny, nz),
            "cell_lengths_A": tuple(float(x) for x in L),
        }

    # Union-Find over labels for periodic merging.
    parent = np.arange(nlab + 1)

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    def merge_faces(face_lo, face_hi) -> None:
        # face_lo, face_hi are 2D label arrays on opposite periodic faces.
        mask = (face_lo > 0) & (face_hi > 0)
        for la, lb in zip(face_lo[mask].ravel(), face_hi[mask].ravel()):
            union(int(la), int(lb))

    merge_faces(labels[0, :, :], labels[-1, :, :])
    merge_faces(labels[:, 0, :], labels[:, -1, :])
    merge_faces(labels[:, :, 0], labels[:, :, -1])

    # Voxel counts per raw label, then aggregate into merged roots.
    counts = np.bincount(labels.ravel(), minlength=nlab + 1)
    counts[0] = 0  # background
    root_counts: dict[int, int] = {}
    for lab in range(1, nlab + 1):
        r = find(lab)
        root_counts[r] = root_counts.get(r, 0) + int(counts[lab])

    voxel_vol = float(np.prod(step))  # volume of one grid cell (A^3)
    sizes = np.array(
        sorted((c * voxel_vol for c in root_counts.values() if c > 0), reverse=True),
        dtype=float,
    )
    box_vol = voxel_vol * nx * ny * nz
    cavity_vox = int(counts.sum())

    return {
        "cavity_fraction": float(cavity_vox * voxel_vol / box_vol),
        "n_cavities": int(sizes.size),
        "cavity_sizes_A3": sizes,
        "largest_A3": float(sizes[0]) if sizes.size else 0.0,
        "r_probe": float(r_probe),
        "grid_spacing_used": tuple(float(s) for s in step),
        "vdw_radii": dict(vdw_radii),
        "grid_shape": (nx, ny, nz),
        "cell_lengths_A": tuple(float(x) for x in L),
    }
