"""Shared trajectory conventions for all Phase-4 analysis (structure, dynamics,
free volume).

These are the LOCKED conventions every analysis module builds on, so that a COM,
a box, or an unwrapping is computed identically everywhere. Getting any of these
wrong is the classic silent MD-analysis bug (a molecule split across a periodic
face gives a nonsense centre of mass; a wrapped coordinate makes a diffusion
coefficient meaningless).

Key facts about our data (verified): ASE ``.traj`` frames store **wrapped**
Cartesian positions and a (possibly fluctuating, NPT) cell. Molecules are laid
out **contiguously** (Packmol writes N copies back-to-back), so molecule ``k`` is
atoms ``[k*apm : (k+1)*apm]`` with the same element order in every block. For
sorbitol that is ``apm=26`` (C6H14O6), ``n_mol=16`` -> 416 atoms.

Two coordinate needs, kept deliberately separate:

* **Structure** (RDF, S(q), Steinhardt, free volume) wants per-frame COMs
  **wrapped into the primary cell**, MIC-safe within each molecule.
* **Dynamics** (MSD, F_s, overlap) wants a COM trajectory **unwrapped in time**
  (continuous across periodic-boundary crossings) so displacements are real.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np


def iter_frames(path: str, start: int = 0, stop: int | None = None, step: int = 1) -> Iterator:
    """Yield ASE ``Atoms`` frames lazily from a ``.traj`` (memory-cheap)."""
    from ase.io import iread

    index = f"{start}:{'' if stop is None else stop}:{step}"
    yield from iread(path, index=index)


def read_frames(path: str, start: int = 0, stop: int | None = None, step: int = 1) -> list:
    """Eagerly read frames into a list (when you need random access / count)."""
    return list(iter_frames(path, start, stop, step))


def n_molecules(atoms, atoms_per_mol: int) -> int:
    if len(atoms) % atoms_per_mol != 0:
        raise ValueError(f"{len(atoms)} atoms not divisible by atoms_per_mol={atoms_per_mol}")
    return len(atoms) // atoms_per_mol


def molecule_masses(atoms, atoms_per_mol: int) -> np.ndarray:
    """Per-molecule total mass (amu), shape ``(n_mol,)``. Assumes identical blocks."""
    m = np.asarray(atoms.get_masses(), float)
    nmol = n_molecules(atoms, atoms_per_mol)
    return m.reshape(nmol, atoms_per_mol).sum(axis=1)


def ase_to_freud_box(atoms):
    """ASE cell -> ``freud.box.Box``.

    freud's ``Box.from_matrix`` takes a 3x3 whose **columns** are the box
    vectors; ASE ``atoms.cell`` stores lattice vectors as **rows**, so we pass
    the transpose. Validated against a known g(r) in the structure tests.
    """
    import freud

    return freud.box.Box.from_matrix(np.asarray(atoms.cell).T)


def molecular_com(atoms, atoms_per_mol: int, wrap: bool = True) -> np.ndarray:
    """Mass-weighted molecular centres of mass, MIC-safe within each molecule.

    Each molecule may straddle a periodic face (some atoms wrapped to the far
    side); a naive average would then land in empty space. We take atom 0 of the
    molecule as an anchor, bring every other atom to its minimum image relative to
    the anchor (in fractional coordinates), average, and optionally wrap the
    resulting COM back into the primary cell.

    Returns ``(n_mol, 3)`` in Angstrom. Set ``wrap=False`` to keep COMs anchored
    near atom 0 (used as the per-frame input to time-unwrapping).
    """
    pos = np.asarray(atoms.get_positions(), float)
    mass = np.asarray(atoms.get_masses(), float)
    cell = np.asarray(atoms.cell, float)
    inv = np.linalg.inv(cell)
    nmol = n_molecules(atoms, atoms_per_mol)

    p = pos.reshape(nmol, atoms_per_mol, 3)
    m = mass.reshape(nmol, atoms_per_mol)
    ref = p[:, :1, :]                       # (nmol,1,3) anchor = atom 0
    d = p - ref
    f = d @ inv                             # to fractional
    f -= np.round(f)                        # minimum image
    d = f @ cell                            # back to Cartesian
    com = ref[:, 0, :] + (m[:, :, None] * d).sum(axis=1) / m.sum(axis=1)[:, None]

    if wrap:
        fcom = com @ inv
        fcom -= np.floor(fcom)              # into [0,1)
        com = fcom @ cell
    return com


def com_trajectory_unwrapped(frames, atoms_per_mol: int):
    """Time-unwrapped COM trajectory for displacement observables (MSD, F_s).

    For each consecutive pair of frames we take the minimum-image COM displacement
    (using that frame's cell, so it tolerates NPT box fluctuation) and accumulate
    it, producing a continuous path with no periodic jumps.

    Returns ``(coms, cells)`` where ``coms`` is ``(n_frames, n_mol, 3)`` unwrapped
    Angstrom and ``cells`` is ``(n_frames, 3, 3)``.
    """
    frames = list(frames)
    if not frames:
        raise ValueError("no frames")
    apm = atoms_per_mol
    wrapped = np.stack([molecular_com(fr, apm, wrap=True) for fr in frames])  # (F,nmol,3)
    cells = np.stack([np.asarray(fr.cell, float) for fr in frames])

    unwrapped = np.empty_like(wrapped)
    unwrapped[0] = wrapped[0]
    for i in range(1, len(frames)):
        cell = cells[i]
        inv = np.linalg.inv(cell)
        d = wrapped[i] - wrapped[i - 1]
        f = d @ inv
        f -= np.round(f)
        d = f @ cell
        unwrapped[i] = unwrapped[i - 1] + d
    return unwrapped, cells
