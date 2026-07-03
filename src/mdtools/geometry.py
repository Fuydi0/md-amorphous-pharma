"""Geometry sanity checks: measure characteristic bond lengths.

After relaxation we ask whether the structure is chemically sensible by
comparing key bond lengths to known reference values. We locate the relevant
atoms with SMARTS substructure matching on the RDKit ``Mol`` (whose atom order
matches the ASE ``Atoms``), then measure the distance in the relaxed ASE
geometry.
"""
from __future__ import annotations

from typing import Any, Sequence


def measure_bonds(atoms, mol, patterns: Sequence[tuple]) -> list[dict[str, Any]]:
    """Measure bond lengths for a set of ``(label, smarts, (a, b), reference)`` specs.

    ``(a, b)`` are positions WITHIN the SMARTS match whose interatomic distance
    is measured. ``reference`` is a literature value in Angstrom for comparison.
    """
    from rdkit import Chem

    out: list[dict[str, Any]] = []
    for label, smarts, (a, b), reference in patterns:
        patt = Chem.MolFromSmarts(smarts)
        match = mol.GetSubstructMatch(patt)
        if not match or max(a, b) >= len(match):
            out.append({"label": label, "found": False})
            continue
        i, j = match[a], match[b]
        d = float(atoms.get_distance(i, j))
        out.append(
            {
                "label": label,
                "found": True,
                "atoms": [int(i), int(j)],
                "distance_A": round(d, 4),
                "reference_A": reference,
                "delta_A": round(d - reference, 4),
            }
        )
    return out


def rmsd_com_removed(atoms_a, atoms_b) -> float:
    """RMSD between two same-ordered geometries after removing center of mass.

    A rough "how much did the structure move" indicator (no rotational
    alignment), in Angstrom.
    """
    import numpy as np

    pa = atoms_a.get_positions() - atoms_a.get_center_of_mass()
    pb = atoms_b.get_positions() - atoms_b.get_center_of_mass()
    return float(np.sqrt(((pa - pb) ** 2).sum(axis=1).mean()))
