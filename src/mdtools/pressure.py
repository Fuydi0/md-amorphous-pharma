"""Phase-5 pressure-treatment: the paired same-seed fork, and the reduced-strain
observables + over-densification controls the pre-registration commits to.

Physics of the experiment (see PLAN_phases4-7.md P5 and
memory/thesis-interpretation-phase5). A fresh sorbitol glass is equilibrated at
P=0 just BELOW the (MD-apparent) glass transition, then the SAME configuration is
forked into two branches:

* **reference** — stays at P=0 for the full protocol wall-time (its only job is to
  supply the matched null: whatever the potential does to an untreated glass held
  the same number of MD steps).
* **treated** — compress to a target pressure, hold (the plastic window where
  molecules can locally rearrange into a denser packing), decompress back to P=0,
  and re-equilibrate.

Both branches are then cooled identically to a common low analysis temperature and
sampled, so the ONLY difference between them is the pressure history. Every reported
number is a paired ``treated - reference`` difference at matched (T, P), which
cancels the systematic biases common to both branches (finite-size, single-seed,
the bulk of MACE's over-densification).

Two rules this module hard-codes, both load-bearing for honesty on this potential:

* **Reduced strain, never absolute volume.** MACE-OFF at its 5 A cutoff sits a few
  percent off the true minimum volume (P4.5: ~1-3% on sorbitol after thermal
  correction). B0/compressibility is validated, absolute V0 is not. So densities are
  reported RELATIVE to the reference branch's own equilibrated V0 (:func:`reduced_density`,
  :func:`volumetric_strain`, :func:`retained_densification`), which makes the residual
  V0 bias cancel.
* **The over-densification artefact lives UNDER the headline observables.** Density,
  e_IS and free volume are exactly the quantities MACE's over-densification biases,
  and the bias is not guaranteed identical across the two branches (the treated one
  spent time hot and compressed). :func:`overdensification_drift_control` (Control #1)
  measures the reference branch's OWN drift so the treated effect is reported ABOVE it,
  and :func:`eis_vs_density_fit` / :func:`eis_excess_delta` (Control #2) test whether a
  lower e_IS survives at MATCHED density instead of just re-encoding "denser".

Units: temperatures K, pressures bar (1 GPa = 1e4 bar), times ps, densities g/cm^3,
volumes A^3, energies eV, e_IS per atom eV/atom.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

GPA_TO_BAR = 1.0e4  # ASE run_npt_mtk takes pressure in bar; 1 GPa = 10 000 bar.


# --------------------------------------------------------------------------- #
# MD orchestration — the fork and its segments (thin wrappers over md.run_npt_mtk)
# --------------------------------------------------------------------------- #
def _ps_to_steps(ps: float, timestep_fs: float) -> int:
    """Number of MD steps to integrate ``ps`` picoseconds at ``timestep_fs``."""
    return max(1, int(round(ps * 1000.0 / timestep_fs)))


def segment(
    atoms,
    temperature_K: float,
    pressure_bar: float,
    ps: float,
    timestep_fs: float = 0.5,
    trajectory: str | None = None,
    loginterval: int = 50,
    tdamp_fs: float = 100.0,
    pdamp_fs: float = 1000.0,
):
    """Run ONE isothermal-isobaric segment (rigorous MTK barostat) for ``ps``.

    Mutates ``atoms`` in place (positions, velocities and cell carry forward to the
    next segment, which is what a continuous treatment protocol requires). Returns
    the :class:`mdtools.md.MDRecorder` so the E(t)/rho(t)/P(t) time series of the
    segment is available (the exploratory "recovery curve"). ``pdamp_fs`` defaults
    heavy (1000x dt) to damp the MTK volume ringing flagged in Phase 2.5.
    """
    from .md import run_npt_mtk

    return run_npt_mtk(
        atoms,
        temperature_K=temperature_K,
        pressure_bar=pressure_bar,
        timestep_fs=timestep_fs,
        steps=_ps_to_steps(ps, timestep_fs),
        tdamp_fs=tdamp_fs,
        pdamp_fs=pdamp_fs,
        trajectory=trajectory,
        loginterval=loginterval,
    )


def ramp_pressure(
    atoms,
    temperature_K: float,
    p_from_bar: float,
    p_to_bar: float,
    ps: float,
    timestep_fs: float = 0.5,
    n_stages: int = 10,
    loginterval: int = 50,
    **seg_kw: Any,
) -> list:
    """Linearly ramp the target pressure from ``p_from_bar`` to ``p_to_bar``.

    Implemented as ``n_stages`` short constant-pressure MTK segments with the
    setpoint stepped each stage (ASE's barostat holds one pressure per ``run``; a
    ramp is a staircase of setpoints). A finite ramp avoids the shock of jumping the
    barostat target discontinuously, which would inject spurious kinetic energy and
    could blow up a compressed, near-Tg glass. Returns the list of per-stage
    recorders. Total ramp time is ``ps``; each stage runs ``ps / n_stages``.
    """
    stage_ps = ps / n_stages
    setpoints = np.linspace(p_from_bar, p_to_bar, n_stages + 1)[1:]  # end of each stage
    recs = []
    for p in setpoints:
        recs.append(
            segment(atoms, temperature_K, float(p), stage_ps, timestep_fs=timestep_fs,
                    loginterval=loginterval, **seg_kw)
        )
    return recs


def pressure_treatment(
    atoms,
    temperature_K: float,
    p_target_bar: float,
    timestep_fs: float = 0.5,
    compress_ps: float = 10.0,
    hold_ps: float = 40.0,
    decompress_ps: float = 10.0,
    reequil_ps: float = 20.0,
    n_ramp_stages: int = 10,
    p_ambient_bar: float = 1.0,
    loginterval: int = 50,
    **seg_kw: Any,
) -> dict[str, Any]:
    """Full treated-branch cycle: compress -> hold -> decompress -> re-equilibrate.

    Mutates ``atoms`` in place; on return it is the treated glass re-equilibrated at
    P=``p_ambient_bar`` and T=``temperature_K``. Returns the recorders for each
    stage and the total wall-time (ps) so the reference branch can be matched
    exactly. The hold is the physically important window: at a temperature just
    below Tg the compressed network can locally rearrange into a denser packing that
    does not fully recover on decompression (the kinetically-trapped, denser state).
    """
    recs: dict[str, Any] = {}
    recs["compress"] = ramp_pressure(
        atoms, temperature_K, p_ambient_bar, p_target_bar, compress_ps,
        timestep_fs=timestep_fs, n_stages=n_ramp_stages, loginterval=loginterval, **seg_kw)
    recs["hold"] = segment(
        atoms, temperature_K, p_target_bar, hold_ps,
        timestep_fs=timestep_fs, loginterval=loginterval, **seg_kw)
    recs["decompress"] = ramp_pressure(
        atoms, temperature_K, p_target_bar, p_ambient_bar, decompress_ps,
        timestep_fs=timestep_fs, n_stages=n_ramp_stages, loginterval=loginterval, **seg_kw)
    recs["reequil"] = segment(
        atoms, temperature_K, p_ambient_bar, reequil_ps,
        timestep_fs=timestep_fs, loginterval=loginterval, **seg_kw)
    total_ps = compress_ps + hold_ps + decompress_ps + reequil_ps
    return {"recorders": recs, "total_ps": total_ps}


def reference_branch(
    atoms,
    temperature_K: float,
    total_ps: float,
    timestep_fs: float = 0.5,
    p_ambient_bar: float = 1.0,
    loginterval: int = 50,
    **seg_kw: Any,
) -> dict[str, Any]:
    """Matched null branch: hold at P=``p_ambient_bar`` for the treated wall-time.

    Same number of MD steps as :func:`pressure_treatment`, same T, only the pressure
    history differs. Mutates ``atoms`` in place. Returns the recorder and total ps.
    """
    rec = segment(atoms, temperature_K, p_ambient_bar, total_ps,
                  timestep_fs=timestep_fs, loginterval=loginterval, **seg_kw)
    return {"recorders": {"hold_p0": rec}, "total_ps": total_ps}


def cool_and_snapshot(
    atoms,
    t_from_K: float,
    t_analysis_K: float,
    timestep_fs: float = 0.5,
    cool_ps: float = 10.0,
    sample_ps: float = 20.0,
    snapshot_every_ps: float = 2.5,
    p_ambient_bar: float = 1.0,
    trajectory: str | None = None,
    n_cool_stages: int = 8,
) -> dict[str, Any]:
    """Cool a branch to the common analysis T at P=0, then sample decorrelated frames.

    Both branches are cooled by the SAME schedule so the comparison is at matched
    (T, P) — the treated/reference difference is then purely the pressure history.
    The sampling segment is written to ``trajectory`` with one frame every
    ``snapshot_every_ps`` (choose >= the energy autocorrelation time for near-
    independent snapshots). Returns the cool + sample recorders and the loginterval
    used for the snapshots.
    """
    from .md import run_npt_mtk

    # staircase cool from t_from to t_analysis at P=0
    temps = np.linspace(t_from_K, t_analysis_K, n_cool_stages + 1)[1:]
    stage_ps = cool_ps / n_cool_stages
    cool_recs = [segment(atoms, float(T), p_ambient_bar, stage_ps, timestep_fs=timestep_fs)
                 for T in temps]

    snap_loginterval = _ps_to_steps(snapshot_every_ps, timestep_fs)
    sample_rec = run_npt_mtk(
        atoms, temperature_K=t_analysis_K, pressure_bar=p_ambient_bar,
        timestep_fs=timestep_fs, steps=_ps_to_steps(sample_ps, timestep_fs),
        trajectory=trajectory, loginterval=snap_loginterval,
    )
    return {"cool_recorders": cool_recs, "sample_recorder": sample_rec,
            "snapshot_loginterval": snap_loginterval}


# --------------------------------------------------------------------------- #
# small statistics helpers
# --------------------------------------------------------------------------- #
def msem(values: Sequence[float]) -> tuple[float, float]:
    """Mean and standard error of the mean over independent samples (NaN-safe)."""
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan")
    mean = float(x.mean())
    sem = float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return mean, sem


def equilibrated_mean(recorder_or_rows, key: str, frac: float = 0.5) -> dict[str, Any]:
    """Block-averaged mean + honest SEM of ``key`` over the last ``frac`` of a segment.

    Takes an :class:`mdtools.md.MDRecorder` (or its ``.rows`` list) and applies
    Flyvbjerg-Petersen block averaging (:func:`mdtools.stats.block_average`) to the
    tail of the time series, where the segment has equilibrated. Returns the mean,
    the correlation-corrected SEM, and the number of points used.
    """
    from . import stats

    rows = getattr(recorder_or_rows, "rows", recorder_or_rows)
    series = np.array([r[key] for r in rows if key in r and np.isfinite(r[key])], float)
    if series.size == 0:
        return {"mean": float("nan"), "sem": float("nan"), "n": 0}
    tail = series[max(1, int(len(series) * (1.0 - frac))):]
    ba = stats.block_average(tail)
    return {"mean": ba["mean"], "sem": ba["sem"], "n": int(ba["n"])}


# --------------------------------------------------------------------------- #
# reduced-strain observables (relative to the potential's OWN V0)
# --------------------------------------------------------------------------- #
def reduced_density(rho: float, rho0_ref: float) -> float:
    """Density expressed relative to the reference branch's own equilibrated rho0.

    ``rho / rho0_ref``. Reporting the ratio (not the absolute g/cm^3) is what makes
    MACE's residual V0 bias cancel: both branches carry the same bias, so their
    ratio is meaningful even though neither absolute value is trustworthy to better
    than a few percent (P4.5).
    """
    return float(rho / rho0_ref)


def volumetric_strain(V: float, V0_ref: float) -> float:
    """Volumetric strain eta = V/V0_ref - 1 relative to the reference V0.

    Negative = compacted relative to the untreated reference. This is the correct,
    bias-cancelling way to state "how much denser" the treated glass is.
    """
    return float(V / V0_ref - 1.0)


def retained_densification(rho_treated: float, rho_ref: float) -> dict[str, float]:
    """Retained (permanent, non-elastic) densification of treated vs reference at P=0.

    Both densities are measured AFTER decompression and re-equilibration at P=0, so
    any difference is the densification the treatment made permanent (an elastic
    response would have recovered on decompression). Returned both as an absolute
    delta and as the reduced (relative) quantity that cancels the V0 bias.
    """
    d_abs = float(rho_treated - rho_ref)
    return {
        "delta_rho_g_cm3": d_abs,
        "reduced": reduced_density(rho_treated, rho_ref),          # rho_t/rho_r
        "retained_strain": float(rho_treated / rho_ref - 1.0),    # fractional densification
        "percent": float(100.0 * (rho_treated / rho_ref - 1.0)),
    }


def paired_delta(treated: dict[str, float], reference: dict[str, float],
                 keys: Sequence[str] | None = None) -> dict[str, float]:
    """Per-observable paired difference ``treated - reference`` (same seed).

    Pass the two branches' scalar summaries (e.g. mean density, mean e_IS, mean
    cavity fraction). Returns ``{key: treated[key] - reference[key]}`` for every key
    present in both (or the given ``keys``). Aggregate these per-seed deltas across
    seeds with :func:`mdtools.stats.paired_difference`.
    """
    if keys is None:
        keys = [k for k in treated if k in reference]
    out = {}
    for k in keys:
        try:
            out[k] = float(treated[k]) - float(reference[k])
        except (TypeError, ValueError):
            continue
    return out


# --------------------------------------------------------------------------- #
# Control #1 — the reference branch's OWN over-densification drift
# --------------------------------------------------------------------------- #
def overdensification_drift_control(
    rho_ref_start: float,
    rho_ref_end: float,
    rho_treated_end: float,
) -> dict[str, Any]:
    """Report the treated effect ABOVE the reference branch's background drift.

    Control #1 (PLAN P5, top priority). MACE over-densifies, and the artefact is not
    guaranteed identical in the two branches, so the paired delta alone is not enough:
    we must also see the reference branch's OWN creep at P=0 (``rho_ref_end -
    rho_ref_start``). If the treated effect (``rho_treated_end - rho_ref_end``) is not
    large compared to that uncontrolled background drift, it is not trustworthy and
    must be flagged rather than averaged.

    Returns the background drift, the treated effect, their ratio, and a boolean
    ``trustworthy`` (effect at least ~2x the background drift magnitude).
    """
    drift = float(rho_ref_end - rho_ref_start)
    effect = float(rho_treated_end - rho_ref_end)
    ratio = float(effect / drift) if drift != 0 else float("inf")
    return {
        "reference_self_drift_g_cm3": drift,
        "treated_effect_g_cm3": effect,
        "effect_over_drift_ratio": ratio,
        "trustworthy": bool(abs(effect) >= 2.0 * abs(drift)),
    }


# --------------------------------------------------------------------------- #
# Control #2 — does a lower e_IS survive at MATCHED density?
# --------------------------------------------------------------------------- #
def eis_vs_density_fit(density: Sequence[float], e_is_per_atom: Sequence[float]) -> dict[str, Any]:
    """Least-squares fit e_IS(rho) = a + b*rho over pooled snapshots.

    Control #2 (PLAN P5). e_IS is the energy of the inherent structure under the
    same PES whose compression response P4.5 validated; if MACE is over-attractive
    at high density, a denser IS is handed a spuriously lower e_IS, so "lower e_IS"
    would merely re-encode "denser". Fitting the e_IS-vs-density trend (ideally over
    the whole pressure ladder, which spreads rho) gives the slope ``b`` needed to
    subtract the density-explained part from the paired Delta e_IS (see
    :func:`eis_excess_delta`).

    Returns slope (eV/atom per g/cm^3), intercept, R^2, residual std, and n.
    """
    rho = np.asarray(density, float)
    e = np.asarray(e_is_per_atom, float)
    m = np.isfinite(rho) & np.isfinite(e)
    rho, e = rho[m], e[m]
    n = len(rho)
    if n < 3 or np.ptp(rho) == 0:
        return {"slope_eV_per_gcm3": float("nan"), "intercept_eV": float("nan"),
                "r2": float("nan"), "resid_std_eV": float("nan"), "n": n}
    b, a = np.polyfit(rho, e, 1)
    pred = a + b * rho
    ss_res = float(np.sum((e - pred) ** 2))
    ss_tot = float(np.sum((e - e.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    resid_std = float(np.std(e - pred, ddof=1)) if n > 2 else float("nan")
    return {"slope_eV_per_gcm3": float(b), "intercept_eV": float(a),
            "r2": float(r2), "resid_std_eV": resid_std, "n": n}


def eis_excess_delta(delta_e_is: float, delta_rho: float, slope_eV_per_gcm3: float) -> dict[str, float]:
    """Split the paired Delta e_IS into a density-explained part and an EXCESS.

    ``density_explained = slope * delta_rho`` is the e_IS change the fitted e_IS(rho)
    trend predicts purely from the treated branch being denser. ``excess =
    delta_e_is - density_explained`` is the part that survives density matching — the
    genuine "deeper basin at the same density" signal. Control #2 passes only if the
    excess is (a) still negative and (b) not consistent with zero once seed SEM is
    in. Do NOT count Delta e_IS and Delta rho as two independent confirmations.
    """
    density_explained = float(slope_eV_per_gcm3 * delta_rho)
    excess = float(delta_e_is - density_explained)
    frac = float(excess / delta_e_is) if delta_e_is != 0 else float("nan")
    return {"delta_e_is_eV": float(delta_e_is),
            "density_explained_eV": density_explained,
            "excess_eV": excess,
            "excess_fraction_of_total": frac}


# --------------------------------------------------------------------------- #
# convergence guard (the known failure mode: a pretty number from a bad relax)
# --------------------------------------------------------------------------- #
def convergence_ok(is_row: dict[str, Any], fmax_tol: float = 1e-3) -> bool:
    """True only if an inherent-structure relaxation genuinely converged.

    Requires BOTH the optimizer's own ``converged`` flag AND ``fmax_final <=
    fmax_tol``. The paracetamol correction (memory: mace-off-paracetamol-accuracy)
    showed an under-converged relaxation can return a plausible but wrong value, so
    every e_IS in Phase 5 must pass this check before it is used.
    """
    try:
        return bool(is_row.get("converged")) and float(
            is_row.get("fmax_final_eV_per_A", np.inf)) <= fmax_tol
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------- #
# COM structural helpers (Delta g(r) / coordination)
# --------------------------------------------------------------------------- #
def _first_peak(x, y, lo: float, hi: float) -> float:
    """Location of the tallest finite peak of y(x) in [lo, hi]; NaN if none."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = (x >= lo) & (x <= hi) & np.isfinite(y)
    if not m.any():
        return float("nan")
    return float(x[m][int(np.argmax(y[m]))])


def com_coordination(atoms, atoms_per_mol: int, r_cut: float) -> float:
    """Mean number of molecular COMs within ``r_cut`` of a COM (MIC), per molecule.

    A first-shell coordination number for the molecular packing. ``r_cut`` should be
    the first minimum of the COM g(r) (capped below L/2). Density-coupled, so use it
    as a paired differential only.
    """
    from . import trajutils as tu

    coms = tu.molecular_com(atoms, atoms_per_mol, wrap=True)
    cell = np.asarray(atoms.cell, float)
    inv = np.linalg.inv(cell)
    n = len(coms)
    d = coms[:, None, :] - coms[None, :, :]
    f = d @ inv
    f -= np.round(f)
    d = f @ cell
    dist = np.linalg.norm(d, axis=2)
    np.fill_diagonal(dist, np.inf)
    return float((dist <= r_cut).sum(axis=1).mean())


# --------------------------------------------------------------------------- #
# observable bundle wired straight into the smoke-test / production output
# --------------------------------------------------------------------------- #
def static_observables(
    frames: Sequence,
    atoms_per_mol: int,
    calc_eis=None,
    fmax: float = 1e-3,
    is_steps: int = 2000,
    r_probe: float = 1.2,
    grid_spacing: float = 0.4,
    coord_rcut: float = 7.0,
) -> dict[str, Any]:
    """Compute every P5 reduced-strain observable over a set of decorrelated frames.

    CPU observables (density, free volume both ways, H-bonds, Steinhardt q6, COM
    g(r) peak + coordination) are averaged over ``frames`` with a SEM. If
    ``calc_eis`` (a float64 MACE calculator) is given, the inherent-structure energy
    is also sampled per frame with an explicit convergence flag on each relaxation
    (the known failure mode). Per-frame density and e_IS are returned so Control #2
    (:func:`eis_vs_density_fit`) can be run on the pooled ladder.

    This is the single wiring point: the smoke test and production P5 both call it,
    so the differential observables are never reconstructed after the fact.
    """
    from . import freevolume, hbonds, landscape, structure
    from .crystal import density_g_cm3

    frames = list(frames)
    dens, cav, vor_m, vor_s, hbpm, oo, q6 = [], [], [], [], [], [], []
    eis, eis_conv, eis_fmax = [], [], []
    g_com_stack = None
    r_com_grid = None

    for a in frames:
        if not bool(np.all(a.pbc)):
            a.pbc = True
        dens.append(density_g_cm3(a))
        cav.append(freevolume.grid_probe_cavities(a, r_probe=r_probe, grid_spacing=grid_spacing)["cavity_fraction"])
        v = freevolume.voronoi_cell_volumes(a, atoms_per_mol=atoms_per_mol)
        vor_m.append(v["mean"]); vor_s.append(v["std"])
        hb = hbonds.count_hbonds(a, atoms_per_mol=atoms_per_mol)
        hbpm.append(hb["per_molecule_mean"])
        oo.append(_mean_oo(a, hb["hbonds"]))
        st = structure.steinhardt(a, l=6, n_neighbors=12, atoms_per_mol=atoms_per_mol)
        q6.append(st["q6_mean"])
        rc = structure.rdf_com(a, atoms_per_mol=atoms_per_mol, bins=90)
        r_com_grid = rc["r"]
        g_com_stack = rc["g"] if g_com_stack is None else g_com_stack + rc["g"]
        if calc_eis is not None:
            row = landscape.inherent_structure(a, calc_eis, fmax=fmax, steps=is_steps)
            eis.append(row["e_is_per_atom_eV"])
            eis_conv.append(convergence_ok(row, fmax_tol=fmax))
            eis_fmax.append(row["fmax_final_eV_per_A"])

    g_com_mean = (g_com_stack / len(frames)) if g_com_stack is not None else None
    rdf_peak = _first_peak(r_com_grid, g_com_mean, 4.0, 7.5) if g_com_mean is not None else float("nan")
    coord = [com_coordination(a, atoms_per_mol, coord_rcut) for a in frames]

    out: dict[str, Any] = {
        "n_frames": len(frames),
        "density_g_cm3": msem(dens),
        "cavity_fraction": msem(cav),
        "voronoi_mean_A3": msem(vor_m),
        "voronoi_std_A3": msem(vor_s),
        "hbonds_per_mol": msem(hbpm),
        "oo_distance_A": msem(oo),
        "q6_mean": msem(q6),
        "rdf_com_first_peak_A": rdf_peak,
        "com_coordination": msem(coord),
        "per_frame": {"density_g_cm3": [float(x) for x in dens]},
    }
    if calc_eis is not None:
        out["e_is_per_atom_eV"] = msem(eis)
        out["e_is_converged_all"] = bool(all(eis_conv)) if eis_conv else False
        out["per_frame"]["e_is_per_atom_eV"] = [float(x) for x in eis]
        out["per_frame"]["e_is_converged"] = [bool(x) for x in eis_conv]
        out["per_frame"]["e_is_fmax_eV_per_A"] = [float(x) for x in eis_fmax]
    return out


def _mean_oo(atoms, hbond_list) -> float:
    """Mean intermolecular donor-O...acceptor-O distance (A) over counted H-bonds."""
    if not hbond_list:
        return float("nan")
    pos = np.asarray(atoms.get_positions(), float)
    cell = np.asarray(atoms.cell, float)
    inv = np.linalg.inv(cell)
    d = np.array([pos[b["donor_O"]] - pos[b["acceptor_O"]] for b in hbond_list])
    f = d @ inv
    f -= np.round(f)
    d = f @ cell
    return float(np.linalg.norm(d, axis=1).mean())
