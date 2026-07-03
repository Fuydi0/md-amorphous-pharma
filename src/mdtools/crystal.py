"""Crystal structure handling for periodic MD.

A molecular crystal is a periodic arrangement of molecules; ASE represents it as
an ``Atoms`` object with a unit cell and periodic boundary conditions (PBC). Two
practical points matter for MLIP-MD:

* **Minimum-image / cutoff.** With PBC an atom must not "see" its own periodic
  image within the potential's cutoff (~5 Angstrom for MACE-OFF). Every cell
  vector must therefore exceed 2 x cutoff (~10 Angstrom), or forces are wrong.
  Small unit cells are tiled into a supercell to satisfy this.
* **Density** is the headline observable for lattice stability: if NPT drifts
  far from the experimental density, something is off.
"""
from __future__ import annotations

from typing import Any

# 1 amu / Angstrom^3 expressed in g/cm^3 (the 1e-24 cm^3/A^3 and g/amu cancel).
_AMU_PER_A3_TO_G_PER_CM3 = 1.66053906660


def load_cif(path: str):
    """Read a CIF into an ASE ``Atoms`` with cell + PBC set."""
    from ase.io import read

    atoms = read(path)
    atoms.pbc = True
    return atoms


def make_supercell_min_length(atoms, min_length: float = 11.0):
    """Tile the cell so every lattice vector is at least ``min_length`` Angstrom.

    Guarantees the minimum-image convention for a potential whose cutoff is below
    ``min_length`` / 2. Returns ``(supercell_atoms, (nx, ny, nz))``.
    """
    import numpy as np

    lengths = atoms.cell.lengths()
    reps = tuple(int(np.ceil(min_length / L)) if L > 0 else 1 for L in lengths)
    return atoms.repeat(reps), reps


def density_g_cm3(atoms) -> float:
    """Mass density in g/cm^3."""
    mass = float(sum(atoms.get_masses()))  # amu
    return mass * _AMU_PER_A3_TO_G_PER_CM3 / float(atoms.get_volume())


def crystal_report(atoms) -> dict[str, Any]:
    """Cell parameters, volume, density and formula — for validation/logging."""
    a, b, c, alpha, beta, gamma = atoms.cell.cellpar()
    return {
        "formula": atoms.get_chemical_formula(),
        "n_atoms": len(atoms),
        "a": round(a, 4),
        "b": round(b, 4),
        "c": round(c, 4),
        "alpha": round(alpha, 3),
        "beta": round(beta, 3),
        "gamma": round(gamma, 3),
        "volume_A3": round(float(atoms.get_volume()), 3),
        "density_g_cm3": round(density_g_cm3(atoms), 4),
    }
