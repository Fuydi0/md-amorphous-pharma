"""Geometry optimization (local energy minimization).

Geometry optimization is NOT molecular dynamics: there is no time, temperature,
or velocity. We sit on the potential energy surface (PES) and walk *downhill*
until the force on every atom is below a threshold — i.e. we find the nearest
local minimum, the molecule's relaxed equilibrium structure.

ASE's BFGS is a quasi-Newton optimizer: it builds an approximate inverse Hessian
(the local curvature of the PES) from successive gradients, which makes it
converge quickly near a minimum. Convergence is judged by ``fmax``: the largest
force magnitude on any single atom, in eV/Angstrom. Smaller fmax = tighter
relaxation. MACE recommends float64 here — force noise in float32 can stall the
last bit of convergence.
"""
from __future__ import annotations

from typing import Any


def relax(
    atoms,
    fmax: float = 0.01,
    steps: int = 500,
    trajectory: str | None = None,
    logfile: str | None = "-",
) -> dict[str, Any]:
    """Relax ``atoms`` (which must already carry a calculator) down to ``fmax``.

    Parameters
    ----------
    atoms:
        ASE ``Atoms`` with ``atoms.calc`` already set.
    fmax:
        Convergence threshold on the max per-atom force (eV/Angstrom).
    steps:
        Hard cap on optimizer iterations.
    trajectory:
        Optional path to write an ASE ``.traj`` of the optimization path.
    logfile:
        ``"-"`` streams per-step energy/fmax to stdout; a path writes a file.

    Returns a summary dict (convergence flag, step count, energies, final fmax).
    """
    from ase.optimize import BFGS

    e_initial = float(atoms.get_potential_energy())
    opt = BFGS(atoms, trajectory=trajectory, logfile=logfile)
    converged = bool(opt.run(fmax=fmax, steps=steps))
    e_final = float(atoms.get_potential_energy())
    forces = atoms.get_forces()
    fmax_final = float((forces**2).sum(axis=1).max() ** 0.5)

    return {
        "converged": converged,
        "n_steps": int(opt.get_number_of_steps()),
        "fmax_target": fmax,
        "energy_initial_eV": e_initial,
        "energy_final_eV": e_final,
        "energy_drop_eV": e_initial - e_final,
        "fmax_final_eV_per_A": fmax_final,
    }
