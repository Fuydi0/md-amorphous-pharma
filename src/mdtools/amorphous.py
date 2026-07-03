"""Build amorphous / liquid starting configurations.

To make a glass we first need a disordered, liquid-density packing of many
molecules in a periodic box. We use **Packmol** to place N copies of a molecule
at a target density without atomic overlaps (it enforces a minimum inter-atom
distance, then randomises positions and orientations). Packmol is the
field-standard tool for this; the DIY alternative (place on a grid and compress)
struggles at liquid density, where molecules must interpenetrate to pack.

The packed box is only a *starting guess*: it is then melted and equilibrated as
a liquid by MD (see ``mdtools.md``) before being quenched into a glass.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

_AMU_PER_A3_TO_G_PER_CM3 = 1.66053906660


def box_length_for_density(n_molecules: int, molar_mass_amu: float, density_g_cm3: float) -> float:
    """Cubic box side (Angstrom) for ``n_molecules`` at a target mass density."""
    total_mass = n_molecules * molar_mass_amu  # amu
    volume = total_mass * _AMU_PER_A3_TO_G_PER_CM3 / density_g_cm3  # A^3
    return volume ** (1.0 / 3.0)


def build_packmol_box(
    mol_atoms,
    n_molecules: int,
    density_g_cm3: float,
    workdir,
    tolerance: float = 2.0,
    seed: int = 1234,
    packmol_exe: str = "packmol",
):
    """Pack ``n_molecules`` copies of ``mol_atoms`` into a cubic periodic box.

    Returns an ASE ``Atoms`` at the target density with cubic cell + PBC set.
    Packmol keeps all atoms at least ``tolerance`` Angstrom apart; residual
    contacts across periodic faces are cleaned up by a subsequent minimization.
    """
    from ase.io import read, write

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    mol_path = workdir / "molecule.xyz"
    out_path = workdir / "packed.xyz"
    write(mol_path, mol_atoms)

    mass = float(sum(mol_atoms.get_masses()))
    L = box_length_for_density(n_molecules, mass, density_g_cm3)

    inp = (
        f"tolerance {tolerance}\n"
        f"seed {seed}\n"
        f"filetype xyz\n"
        f"output {out_path.name}\n"
        f"structure {mol_path.name}\n"
        f"  number {n_molecules}\n"
        f"  inside box 0. 0. 0. {L:.3f} {L:.3f} {L:.3f}\n"
        f"end structure\n"
    )
    inp_path = workdir / "packmol.inp"
    inp_path.write_text(inp)

    with open(inp_path) as fh:
        proc = subprocess.run(
            [packmol_exe], stdin=fh, cwd=workdir, capture_output=True, text=True
        )
    if not out_path.exists():
        raise RuntimeError(
            "Packmol did not produce output.\n"
            f"stdout tail:\n{proc.stdout[-1500:]}\nstderr tail:\n{proc.stderr[-1500:]}"
        )

    atoms = read(out_path)
    atoms.set_cell([L, L, L])
    atoms.pbc = True
    return atoms
