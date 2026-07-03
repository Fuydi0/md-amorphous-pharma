"""Inherent-structure sampling: the depth of the glass in its energy landscape.

This is the headline observable of the *procedural* reading of the thesis
("pressure-treatment reaches a more RELAXED glass fast"). The idea (Stillinger &
Weber) is to strip the thermal jiggle from a configuration and ask only *which
basin* it sits in: instantaneously quench a snapshot to its nearest local
potential-energy minimum (the "inherent structure") and record that minimized
energy. Averaged over decorrelated snapshots, the mean inherent-structure (IS)
energy is a clean, vibration-free measure of how deep in the landscape the glass
has settled. A more relaxed / aged / pressure-densified glass sits in DEEPER
basins -> LOWER mean IS energy. It is the simulational analogue of the enthalpy
recovered in a DSC aging experiment (i.e. of a lowered fictive temperature).

Why it is the right tool on this hardware: it is a DIFFERENCE of well-defined
minima (paired treated-minus-reference), so the ~4.6% per-quench density noise
and thermal noise cancel or average out — the regime where MACE-OFF-MD is
trustworthy (cf. the DeltaCp success), unlike the fragile absolute Tg.

Three rules encoded here, all important:

* **Minimize POSITIONS ONLY, cell FIXED.** Relaxing the cell during minimization
  would let the box shrink and double-count the density/volume signal we measure
  separately; the IS energy must reflect the basin at the given density.
* **Use float64.** MACE force noise in float32 stalls the last decade of
  convergence. The Phase-4 calibration (scripts/phase4_validate.py --eis) measured
  a float32-vs-float64 gap of ~0.95 meV/atom on a 416-atom glass -- comparable to
  the per-snapshot e_IS scatter (SEM ~1.2 meV/atom), so it is worth eliminating.
* **LBFGS is the production minimizer.** The same calibration showed FIRE and
  LBFGS reach the SAME inherent structure to 0.001 meV/atom (the answer is not a
  minimizer artefact), but LBFGS gets there in ~270-400 steps vs FIRE's ~2000+ on
  416 atoms -- ~5x cheaper for identical physics. LBFGS is therefore the default;
  FIRE remains available as a robust fallback if LBFGS ever struggles on a strained
  (e.g. freshly decompressed) configuration.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

from ase import units

_MINIMIZERS = ("FIRE", "LBFGS", "BFGS")


def _make_optimizer(name: str, atoms):
    name = name.upper()
    if name == "FIRE":
        from ase.optimize import FIRE

        return FIRE(atoms, logfile=None)
    if name == "LBFGS":
        from ase.optimize import LBFGS

        return LBFGS(atoms, logfile=None)
    if name == "BFGS":
        from ase.optimize import BFGS

        return BFGS(atoms, logfile=None)
    raise ValueError(f"unknown minimizer {name!r}; choose from {_MINIMIZERS}")


def inherent_structure(atoms, calc, fmax: float = 1e-3, steps: int = 2000,
                       minimizer: str = "LBFGS") -> dict[str, Any]:
    """Quench ONE configuration to its local PES minimum (cell fixed) and report it.

    ``atoms`` is copied (the input is not mutated). ``calc`` is an already-built
    MACE calculator (reuse ONE across many frames — building it is the slow part).
    Returns the IS energy (total and per-atom, eV), the IS pressure (virial only;
    at a minimum the kinetic term is zero) in bar, convergence flag, step count,
    and the energy drop from the thermal configuration to its inherent structure.
    """
    a = atoms.copy()
    a.pbc = True
    a.calc = calc
    e_thermal = float(a.get_potential_energy())
    opt = _make_optimizer(minimizer, a)
    converged = bool(opt.run(fmax=fmax, steps=steps))
    e_is = float(a.get_potential_energy())
    forces = a.get_forces()
    fmax_final = float((forces ** 2).sum(axis=1).max() ** 0.5)
    # IS (virial) pressure: p = -tr(sigma)/3. No kinetic term at a 0 K minimum.
    try:
        stress = a.get_stress(voigt=False)
        p_bar = -float(np.trace(stress)) / 3.0 / units.bar
    except Exception:  # noqa: BLE001
        p_bar = float("nan")
    n = len(a)
    return {
        "e_is_eV": e_is,
        "e_is_per_atom_eV": e_is / n,
        "e_thermal_eV": e_thermal,
        "e_drop_eV": e_thermal - e_is,
        "is_pressure_bar": p_bar,
        "converged": converged,
        "n_steps": int(opt.get_number_of_steps()),
        "fmax_final_eV_per_A": fmax_final,
        "n_atoms": n,
    }


def sample_inherent_structures(frames, calc, fmax: float = 1e-3, steps: int = 2000,
                               minimizer: str = "LBFGS",
                               progress: Callable[[int, dict], None] | None = None
                               ) -> dict[str, Any]:
    """Sample IS energy over a set of (decorrelated) snapshots and average.

    ``frames`` is an iterable of ASE ``Atoms`` (choose snapshots spaced by at least
    the energy autocorrelation time so they are ~independent; see
    ``mdtools.stats.integrated_autocorr_time``). Returns per-frame IS energies plus
    the mean e_IS/atom with a standard error over frames (the frames are treated as
    independent samples). Also returns mean IS pressure.

    ``progress(i, row)`` is called after each frame if given (cheap live logging of
    a slow loop).
    """
    rows: list[dict[str, Any]] = []
    for i, fr in enumerate(frames):
        row = inherent_structure(fr, calc, fmax=fmax, steps=steps, minimizer=minimizer)
        rows.append(row)
        if progress is not None:
            progress(i, row)

    epa = np.array([r["e_is_per_atom_eV"] for r in rows], float)
    n = len(epa)
    mean = float(epa.mean()) if n else float("nan")
    sem = float(epa.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    pres = np.array([r["is_pressure_bar"] for r in rows], float)
    return {
        "n_frames": n,
        "e_is_per_atom_mean_eV": mean,
        "e_is_per_atom_sem_eV": sem,
        "e_is_per_atom_std_eV": float(epa.std(ddof=1)) if n > 1 else float("nan"),
        "is_pressure_bar_mean": float(np.nanmean(pres)) if n else float("nan"),
        "n_converged": int(sum(r["converged"] for r in rows)),
        "fmax": fmax,
        "minimizer": minimizer,
        "per_frame": rows,
    }


def paired_delta_e_is(treated_frames, reference_frames, calc, **kw) -> dict[str, Any]:
    """Convenience: mean IS energy of a treated set minus a reference set (eV/atom).

    For the Phase-5 paired design, ``treated_frames`` and ``reference_frames`` are
    the two branches of the SAME seed. A negative ``delta_e_is_per_atom`` means the
    treated glass is deeper in the landscape (more relaxed). Report per seed, then
    aggregate across seeds with ``mdtools.stats.paired_difference``.
    """
    t = sample_inherent_structures(treated_frames, calc, **kw)
    r = sample_inherent_structures(reference_frames, calc, **kw)
    return {
        "delta_e_is_per_atom_eV": t["e_is_per_atom_mean_eV"] - r["e_is_per_atom_mean_eV"],
        "treated": t,
        "reference": r,
    }
