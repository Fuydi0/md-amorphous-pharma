"""Molecular dynamics drivers: NVT (Langevin) and NPT (Berendsen).

Ensembles (which macroscopic quantities are held fixed):

* **NVE** - isolated system, energy conserved (pure Newtonian dynamics).
* **NVT** (canonical) - fixed temperature via a *thermostat*. Temperature is
  just average kinetic energy: ``(3/2) N k_B T = <E_kin>``; the thermostat
  exchanges energy with a virtual heat bath to hold ``<T>``.
* **NPT** (isothermal-isobaric) - fixed temperature AND pressure; a *barostat*
  rescales the cell to hold ``<P>``. This lets a crystal find its equilibrium
  density at a given (T, P).

We use ASE's **Langevin** thermostat (stochastic, robust for equilibration) and
the **Berendsen** NPT barostat. Berendsen gives the correct mean density quickly
and is forgiving (no upper-triangular-cell requirement like ASE's full
Nose-Hoover-Parrinello-Rahman ``NPT``), but it does NOT reproduce rigorous
canonical fluctuations — fine for a lattice-stability check, not for production
thermodynamic averages.
"""
from __future__ import annotations

from typing import Any, Callable

from ase import units

# Same conversion as crystal.density_g_cm3, duplicated to keep this module standalone.
_AMU_PER_A3_TO_G_PER_CM3 = 1.66053906660


def initialize_velocities(
    atoms, temperature_K: float, seed: int = 1234, zero_rotation: bool = False
) -> None:
    """Draw initial velocities from a Maxwell-Boltzmann distribution at ``T``.

    Removes net linear momentum (no spurious drift). ``zero_rotation`` only makes
    sense for isolated molecules/clusters — leave False for a periodic crystal.
    """
    import numpy as np
    from ase.md.velocitydistribution import (
        MaxwellBoltzmannDistribution,
        Stationary,
        ZeroRotation,
    )

    np.random.seed(seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_K)
    Stationary(atoms)
    if zero_rotation:
        ZeroRotation(atoms)


class MDRecorder:
    """Observer that snapshots thermodynamic state every time it is called.

    Attach with ``dyn.attach(recorder, interval=n)``. Reads cached quantities
    (positions/velocities already evaluated for the step), so it is cheap —
    except stress, which is only read when ``log_stress`` is True (the NPT
    barostat computes it anyway, so it is free there).
    """

    def __init__(self, dyn, atoms, timestep_fs: float, log_stress: bool = False):
        self.dyn = dyn
        self.atoms = atoms
        self.timestep_fs = timestep_fs
        self.log_stress = log_stress
        self.rows: list[dict[str, Any]] = []

    def __call__(self) -> None:
        a = self.atoms
        volume = float(a.get_volume())
        mass = float(sum(a.get_masses()))
        row: dict[str, Any] = {
            "step": int(self.dyn.nsteps),
            "time_ps": self.dyn.nsteps * self.timestep_fs / 1000.0,
            "T_K": float(a.get_temperature()),
            "epot_eV": float(a.get_potential_energy()),
            "ekin_eV": float(a.get_kinetic_energy()),
            "volume_A3": volume,
            "density_g_cm3": mass * _AMU_PER_A3_TO_G_PER_CM3 / volume,
        }
        if self.log_stress:
            try:
                import numpy as np

                # Total MD pressure = ideal-gas (kinetic) term + virial (potential)
                # term. get_stress() returns ONLY the potential/virial stress, so
                # the kinetic part 2*KE/(3V) must be added explicitly or the
                # pressure reads thousands of bar too low.
                stress = a.get_stress(voigt=False)  # eV/A^3, cached during NPT
                p_virial = -float(np.trace(stress)) / 3.0
                p_kinetic = 2.0 * float(a.get_kinetic_energy()) / (3.0 * volume)
                row["pressure_bar"] = (p_virial + p_kinetic) / units.bar
            except Exception:
                pass
        self.rows.append(row)


def run_nvt(
    atoms,
    temperature_K: float = 300.0,
    timestep_fs: float = 1.0,
    steps: int = 2000,
    friction: float = 0.02,
    trajectory: str | None = None,
    loginterval: int = 50,
) -> MDRecorder:
    """Run NVT (Langevin). ``friction`` is in ASE units (~0.02 ~ 0.5 ps coupling)."""
    from ase.md.langevin import Langevin

    dyn = Langevin(
        atoms,
        timestep=timestep_fs * units.fs,
        temperature_K=temperature_K,
        friction=friction,
        trajectory=trajectory,
        loginterval=loginterval,
    )
    rec = MDRecorder(dyn, atoms, timestep_fs, log_stress=False)
    dyn.attach(rec, interval=loginterval)
    dyn.run(steps)
    return rec


def run_npt_berendsen(
    atoms,
    temperature_K: float = 300.0,
    pressure_bar: float = 1.0,
    timestep_fs: float = 1.0,
    steps: int = 5000,
    taut_fs: float = 100.0,
    taup_fs: float = 1000.0,
    bulk_modulus_GPa: float = 10.0,
    trajectory: str | None = None,
    loginterval: int = 50,
) -> MDRecorder:
    """Run NPT with the Berendsen barostat (isotropic cell scaling).

    ``taut``/``taup`` are thermostat/barostat coupling times; ``compressibility``
    is ~1/bulk modulus (organic molecular crystals ~10 GPa).
    """
    from ase.md.nptberendsen import NPTBerendsen

    dyn = NPTBerendsen(
        atoms,
        timestep=timestep_fs * units.fs,
        temperature_K=temperature_K,
        pressure_au=pressure_bar * units.bar,
        taut=taut_fs * units.fs,
        taup=taup_fs * units.fs,
        compressibility_au=1.0 / (bulk_modulus_GPa * units.GPa),
        trajectory=trajectory,
        loginterval=loginterval,
    )
    rec = MDRecorder(dyn, atoms, timestep_fs, log_stress=True)
    dyn.attach(rec, interval=loginterval)
    dyn.run(steps)
    return rec


def run_quench(
    atoms,
    T_start: float = 500.0,
    T_end: float = 150.0,
    dT: float = 10.0,
    rate_K_per_ps: float = 40.0,
    pressure_bar: float = 1.0,
    timestep_fs: float = 0.5,
    bulk_modulus_GPa: float = 3.0,
    trajectory: str | None = None,
    loginterval: int = 20,
) -> list[dict[str, Any]]:
    """Stepwise NPT melt-quench from ``T_start`` down to ``T_end``.

    The temperature is lowered in ``dT`` decrements; each plateau is held for
    ``dT / rate_K_per_ps`` of MD (so the overall cooling rate is
    ``rate_K_per_ps`` K/ps) under the Berendsen barostat, which tracks the
    equilibrium density at each T quickly and cleanly (we want the mean density
    vs T to locate the glass transition, not fluctuations).

    Returns one row per temperature (set T, measured T, density, potential
    energy) — a density/energy-vs-T curve whose slope change marks Tg. Writes one
    trajectory frame per temperature if ``trajectory`` is given.
    """
    import numpy as np
    from ase.md.nptberendsen import NPTBerendsen

    n = int(round((T_start - T_end) / dT)) + 1
    temps = [T_start - i * dT for i in range(n)]
    seg_steps = max(1, int(round((dT / rate_K_per_ps) * 1000.0 / timestep_fs)))

    traj = None
    if trajectory:
        from ase.io.trajectory import Trajectory

        traj = Trajectory(trajectory, "w", atoms)

    rows: list[dict[str, Any]] = []
    for T in temps:
        dyn = NPTBerendsen(
            atoms,
            timestep=timestep_fs * units.fs,
            temperature_K=T,
            pressure_au=pressure_bar * units.bar,
            taut=100 * units.fs,
            taup=500 * units.fs,  # responsive barostat so density tracks T during the ramp
            compressibility_au=1.0 / (bulk_modulus_GPa * units.GPa),
            loginterval=loginterval,
        )
        seg = MDRecorder(dyn, atoms, timestep_fs, log_stress=False)
        dyn.attach(seg, interval=loginterval)
        dyn.run(seg_steps)

        last = seg.rows[max(1, len(seg.rows) // 2) * -1:]  # average over 2nd half
        epot = float(np.mean([r["epot_eV"] for r in last]))
        rows.append(
            {
                "T_set": float(T),
                "T_K": float(np.mean([r["T_K"] for r in last])),
                "density_g_cm3": float(np.mean([r["density_g_cm3"] for r in last])),
                "epot_eV": epot,
                "epot_per_atom": epot / len(atoms),
            }
        )
        if traj is not None:
            traj.write()
    if traj is not None:
        traj.close()
    return rows


def run_npt_mtk(
    atoms,
    temperature_K: float = 300.0,
    pressure_bar: float = 1.0,
    timestep_fs: float = 1.0,
    steps: int = 8000,
    tdamp_fs: float = 100.0,
    pdamp_fs: float = 1000.0,
    trajectory: str | None = None,
    loginterval: int = 50,
) -> MDRecorder:
    """Run isotropic NPT with the rigorous Martyna-Tobias-Klein (MTK) barostat.

    Unlike Berendsen, ``IsotropicMTKNPT`` (Nose-Hoover-chain thermostat + MTK
    barostat) samples the *correct* isothermal-isobaric ensemble, with proper
    pressure/temperature fluctuations. It scales the cell isotropically
    (volume only, shape fixed) via ``cell = cell0 * exp(eps)``, so there is no
    upper-triangular-cell requirement. This is the barostat to use for amorphous
    systems (Phase 3) and for a trustworthy density.

    ``tdamp``/``pdamp`` are the thermostat/barostat timescales (ASE docs suggest
    ~100x and ~1000x the timestep).
    """
    from ase.md.nose_hoover_chain import IsotropicMTKNPT

    dyn = IsotropicMTKNPT(
        atoms,
        timestep=timestep_fs * units.fs,
        temperature_K=temperature_K,
        pressure_au=pressure_bar * units.bar,
        tdamp=tdamp_fs * units.fs,
        pdamp=pdamp_fs * units.fs,
        trajectory=trajectory,
        loginterval=loginterval,
    )
    rec = MDRecorder(dyn, atoms, timestep_fs, log_stress=True)
    dyn.attach(rec, interval=loginterval)
    dyn.run(steps)
    return rec
