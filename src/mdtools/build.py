"""Build 3D molecular structures from SMILES.

A SMILES string encodes *connectivity* (which atoms bond to which) but not 3D
coordinates. To run MACE we need actual atomic positions, so we use RDKit to:

  1. parse the SMILES and add explicit hydrogens,
  2. embed a 3D conformer (distance geometry, ETKDG), and
  3. clean it up with a cheap classical force field (MMFF) as a *starting guess*.

The MMFF geometry is only a reasonable seed — the physically meaningful
relaxation is done afterwards by MACE-OFF (see ``mdtools.optimize.relax``).
RDKit's atom ordering is preserved into the returned ASE ``Atoms``, so the same
indices can later be used to query specific bonds from the RDKit ``Mol``.
"""
from __future__ import annotations

from typing import Any


def molecule_from_smiles(
    smiles: str, seed: int = 1234, mmff_steps: int = 500
) -> tuple[Any, Any]:
    """SMILES -> (ase.Atoms, rdkit.Chem.Mol) with a shared atom ordering."""
    from ase import Atoms
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise RuntimeError(f"RDKit 3D embedding failed for SMILES: {smiles!r}")
    # MMFF pre-optimization: a cheap classical clean-up of the embedded guess.
    # Return code 1 (not fully converged) is acceptable — MACE does the real work.
    AllChem.MMFFOptimizeMolecule(mol, maxIters=mmff_steps)

    conf = mol.GetConformer()
    positions = conf.GetPositions()  # (N, 3) array in Angstrom
    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    atoms = Atoms(symbols=symbols, positions=positions)
    return atoms, mol
