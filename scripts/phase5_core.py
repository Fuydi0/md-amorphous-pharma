"""Phase 5 CORE — Step A of the pre-registration: paired same-seed pressure treatment
of the sorbitol glass, 0.8 GPa x 4 pairs (seeds 1001-1004).

This is the production run (~1.5 GPU-days). It executes, per seed, ONE branch-late/
branch-once paired treatment exactly as frozen in runs/phase5/PREREGISTRATION.md
(sections 2/5/6/7/8, PS-3 revised hold = 150 ps):

  parent glass -> equilibrate 20 ps @ P=0, 350 K -> FORK once into
    TREATED   : compress 10 ps (0.08 GPa/ps) -> hold 150 ps @ 0.8 GPa -> decompress
                10 ps -> re-equilibrate 20 ps @ P=0
    REFERENCE : hold 190 ps @ P=0 (matched wall)
  cool BOTH 15 ps -> 150 K -> sample 25 ps (1 frame/2.5 ps, drop first) -> observables.

Every number is a paired treated-minus-reference difference in REDUCED strain, plus
Control #1 (over-densification drift) and Control #2 (e_IS-vs-density excess). The
4 pairs are aggregated with stats.paired_difference (mean Delta, SEM, |delta|/sigma).

Potential: MACE-OFF medium 5 A (MANDATORY), cueq EVERYWHERE (MD float32, e_IS
float64). e_IS convergence guarded per relaxation (converged AND fmax<=1e-3); a
failure writes a *.FAILED.json and exits non-zero (the paracetamol failure mode).

RESUME AFTER SHUTDOWN (the PC will be powered off mid-run):
  * Idempotent per seed: a finished pair writes runs/phase5/core_seed<seed>_p0.8GPa.json;
    at startup, seeds with a valid JSON are skipped. Re-run the SAME command to resume.
  * Mid-pair: the live atomic state (positions+velocities+cell) + a protocol cursor are
    checkpointed atomically every ~20 ps (an observer on the running integrator, so the
    long hold is NOT chopped / the barostat is not reset except at an actual resume).
    An interrupted pair resumes from its last checkpoint.
  * The final aggregate (core_summary.json + a dated PS in PREREGISTRATION.md) is
    computed ONLY once all 4 seed JSONs exist.

Run (repo root, `md` env), resumable by re-running verbatim:
    python scripts/phase5_core.py
Fast self-test of the whole pipeline (tiny durations, 1 seed, separate dir):
    python scripts/phase5_core.py --test
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ase import units  # noqa: E402
from ase.io import read, write  # noqa: E402
from ase.io.trajectory import Trajectory  # noqa: E402
from ase.md.nose_hoover_chain import IsotropicMTKNPT  # noqa: E402

from mdtools import landscape, pressure as P, stats, trajutils  # noqa: E402
from mdtools.crystal import density_g_cm3  # noqa: E402
from mdtools.md import MDRecorder, initialize_velocities  # noqa: E402
from mdtools.potentials import make_mace_off_calc  # noqa: E402
from mdtools.seeds import set_global_seed  # noqa: E402

APM = 26                       # sorbitol C6H14O6 -> 416 atoms
LOG_INTERVAL_STEPS = 100       # MDRecorder cadence (0.05 ps at dt=0.5 fs)


# --------------------------------------------------------------------------- #
# atomic persistence (survive an abrupt power-off: temp file + os.replace)
# --------------------------------------------------------------------------- #
def _atomic_write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_atoms(path: Path, atoms) -> None:
    """Persist positions+velocities+cell as a single-frame .traj (momenta preserved).

    The temp file MUST keep a ``.traj`` extension or ASE cannot infer the format.
    """
    tmp = path.parent / (path.stem + ".writing.traj")
    write(str(tmp), atoms)
    os.replace(tmp, path)


def _read_state(path: Path, calc, seed: int, t_hold: float):
    a = read(str(path))
    a.pbc = True
    a.calc = calc
    if "momenta" not in a.arrays:            # velocities lost -> re-thermalize (rare fallback)
        initialize_velocities(a, temperature_K=t_hold, seed=seed)
    return a


# --------------------------------------------------------------------------- #
# durations (production; --test scales them down) -> flat segment list
# --------------------------------------------------------------------------- #
def production_durations() -> dict:
    return dict(prefork=20.0, compress=10.0, hold=150.0, decompress=10.0, reequil=20.0,
                cool=15.0, sample=25.0, frame_every=2.5, ramp_stages=10, cool_stages=8)


def test_durations() -> dict:
    return dict(prefork=0.5, compress=1.0, hold=1.0, decompress=1.0, reequil=0.5,
                cool=0.5, sample=2.0, frame_every=0.5, ramp_stages=2, cool_stages=2)


def build_segments(d: dict, p_target_bar: float, t_hold: float, t_analysis: float,
                   paths: dict) -> list[dict]:
    """Flat, ordered list of constant-(T,P) segments. Ramps/cools are pre-expanded
    into short staircase stages; the long constant legs stay single (continuous)."""
    segs: list[dict] = []

    def add(branch, T, Pbar, ps, long=False, measure=None, frame_traj=None, frame_every=None):
        segs.append(dict(branch=branch, T=float(T), P_bar=float(Pbar), ps=float(ps),
                         long=long, measure=measure, frame_traj=frame_traj, frame_every=frame_every))

    p0 = 1.0
    add("parent", t_hold, p0, d["prefork"], long=True, measure="rho_fork")
    # compress ramp p0 -> p_target
    ns = d["ramp_stages"]
    for i in range(ns):
        add("treated", t_hold, p0 + (p_target_bar - p0) * (i + 1) / ns, d["compress"] / ns)
    add("treated", t_hold, p_target_bar, d["hold"], long=True, measure="rho_load")
    # decompress ramp p_target -> p0
    for i in range(ns):
        add("treated", t_hold, p_target_bar + (p0 - p_target_bar) * (i + 1) / ns, d["decompress"] / ns)
    add("treated", t_hold, p0, d["reequil"], long=True, measure="rho_treated_p0")
    # treated cool 350 -> 150
    ncs = d["cool_stages"]
    for i in range(ncs):
        add("treated", t_hold + (t_analysis - t_hold) * (i + 1) / ncs, p0, d["cool"] / ncs)
    # sample segments are NOT checkpointed mid-way (long=False): the frame trajectory
    # is written in OVERWRITE mode, so an interrupted sample is simply redone whole
    # (<=25 ps) on resume with no risk of duplicate frames.
    add("treated", t_analysis, p0, d["sample"], long=False,
        frame_traj=paths["treated_sample"], frame_every=d["frame_every"])
    # reference: matched wall at P=0 = compress+hold+decompress+reequil
    ref_hold = d["compress"] + d["hold"] + d["decompress"] + d["reequil"]
    add("reference", t_hold, p0, ref_hold, long=True, measure="rho_ref_p0")
    for i in range(ncs):
        add("reference", t_hold + (t_analysis - t_hold) * (i + 1) / ncs, p0, d["cool"] / ncs)
    add("reference", t_analysis, p0, d["sample"], long=False,
        frame_traj=paths["reference_sample"], frame_every=d["frame_every"])
    return segs


def _ps_to_steps(ps: float, dt: float) -> int:
    return max(1, int(round(ps * 1000.0 / dt)))


# --------------------------------------------------------------------------- #
# one continuous constant-(T,P) segment with in-flight checkpointing
# --------------------------------------------------------------------------- #
def run_segment(atoms, seg: dict, base_done_ps: float, dt: float, ckpt_every_ps: float,
                on_checkpoint, tdamp_fs=100.0, pdamp_fs=1000.0):
    """Integrate the REMAINING part of a segment continuously (no barostat reset).

    ``on_checkpoint(cur_ps)`` is called every ~``ckpt_every_ps`` of integration (only
    for long segments) so the live state + cursor are flushed to disk; the integrator
    keeps running (a mere observer), so the physics of a long hold is not chopped.
    Returns the MDRecorder (for the tail-averaged density/pressure measurement) or
    None if nothing remained to run.
    """
    remaining = seg["ps"] - base_done_ps
    if remaining <= 1e-9:
        return None
    dyn = IsotropicMTKNPT(atoms, timestep=dt * units.fs, temperature_K=seg["T"],
                          pressure_au=seg["P_bar"] * units.bar,
                          tdamp=tdamp_fs * units.fs, pdamp=pdamp_fs * units.fs)
    rec = MDRecorder(dyn, atoms, dt, log_stress=True)
    dyn.attach(rec, interval=LOG_INTERVAL_STEPS)

    if seg.get("frame_traj"):
        # overwrite mode: a redone (resumed) sample segment does not duplicate frames
        tr = Trajectory(seg["frame_traj"], "w", atoms)
        dyn.attach(lambda: tr.write(), interval=_ps_to_steps(seg["frame_every"], dt))

    if seg["long"] and on_checkpoint is not None:
        def _ck():
            on_checkpoint(base_done_ps + dyn.nsteps * dt / 1000.0)
        dyn.attach(_ck, interval=_ps_to_steps(ckpt_every_ps, dt))

    dyn.run(_ps_to_steps(remaining, dt))
    return rec


def _measure(rec, seg: dict) -> dict:
    """Tail-averaged (block-SEM) density (+ pressure for the loaded hold) of a segment."""
    out = {"density": P.equilibrated_mean(rec, "density_g_cm3", frac=0.5)}
    if seg["measure"] == "rho_load":
        out["pressure_bar"] = P.equilibrated_mean(rec, "pressure_bar", frac=0.5)
    return out


# --------------------------------------------------------------------------- #
# per-seed cursor / branch-live bookkeeping
# --------------------------------------------------------------------------- #
def _branch_live_path(paths: dict, branch: str) -> Path:
    return paths["resume_dir"] / f"live_{branch}.traj"


def _load_cursor(paths: dict) -> dict:
    cp = paths["cursor"]
    if cp.exists():
        try:
            return json.loads(cp.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
    return {"seg_i": 0, "ps_done": 0.0, "measured": {}}


def _get_branch_atoms(branch: str, paths: dict, calc, seed: int, t_hold: float):
    live = _branch_live_path(paths, branch)
    if live.exists():
        return _read_state(live, calc, seed, t_hold)
    if branch == "parent":
        a = read(str(paths["glass"])); a.pbc = True; a.calc = calc
        initialize_velocities(a, temperature_K=t_hold, seed=seed)
        return a
    # treated / reference both fork from the saved fork-point
    return _read_state(paths["forkpoint"], calc, seed, t_hold)


# --------------------------------------------------------------------------- #
# process ONE seed (idempotent + mid-pair resumable)
# --------------------------------------------------------------------------- #
def process_seed(seed: int, calc_md, calc_eis, durations: dict, p_gpa: float,
                 t_hold: float, t_analysis: float, dt: float, fmax: float,
                 ckpt_every_ps: float, outdir: Path) -> str:
    result_json = outdir / f"core_seed{seed}_p{p_gpa:g}GPa.json"
    if result_json.exists():
        return "skipped"

    p_target_bar = p_gpa * P.GPA_TO_BAR
    resume_dir = outdir / "_resume" / f"seed{seed}"
    resume_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "glass": ROOT / f"runs/phase3e/sorbitol_glass_seed{seed}.xyz",
        "resume_dir": resume_dir,
        "cursor": resume_dir / "cursor.json",
        "forkpoint": resume_dir / "forkpoint.traj",
        "treated_sample": str(outdir / f"core_seed{seed}_treated_sample.traj"),
        "reference_sample": str(outdir / f"core_seed{seed}_reference_sample.traj"),
    }
    if not paths["glass"].exists():
        print(f"  seed {seed}: ERROR glass not found {paths['glass']}"); return "error"

    set_global_seed(seed)
    segments = build_segments(durations, p_target_bar, t_hold, t_analysis, paths)
    cursor = _load_cursor(paths)
    print(f"\n=== seed {seed} === (resume at segment {cursor['seg_i']}/{len(segments)}, "
          f"ps_done {cursor['ps_done']:.1f})", flush=True)

    # ---- MD: walk the segment list from the cursor -------------------------- #
    while cursor["seg_i"] < len(segments):
        seg = segments[cursor["seg_i"]]
        atoms = _get_branch_atoms(seg["branch"], paths, calc_md, seed, t_hold)
        base_done = cursor["ps_done"]

        def _on_ckpt(cur_ps, _branch=seg["branch"], _atoms=atoms):
            _atomic_write_atoms(_branch_live_path(paths, _branch), _atoms)
            cursor["ps_done"] = cur_ps
            _atomic_write_json(paths["cursor"], cursor)

        rec = run_segment(atoms, seg, base_done, dt, ckpt_every_ps, _on_ckpt)

        # persist final state of this segment
        _atomic_write_atoms(_branch_live_path(paths, seg["branch"]), atoms)
        if seg["branch"] == "parent":                       # fork point captured once
            _atomic_write_atoms(paths["forkpoint"], atoms)

        # measurement (with a short fresh sub-run if this segment was already complete
        # on resume and its measurement had not been stored yet)
        if seg["measure"]:
            if rec is None and seg["measure"] not in cursor["measured"]:
                rec = run_segment(atoms, {**seg, "ps": 3.0, "frame_traj": None},
                                  0.0, dt, ckpt_every_ps, None)
            if rec is not None:
                cursor["measured"][seg["measure"]] = _measure(rec, seg)

        cursor["seg_i"] += 1
        cursor["ps_done"] = 0.0
        _atomic_write_json(paths["cursor"], cursor)
        lab = seg["measure"] or ("sample" if seg.get("frame_traj") else seg["branch"])
        print(f"  seg {cursor['seg_i']:>2}/{len(segments)} done [{seg['branch']:>9} "
              f"{seg['P_bar']:7.0f}bar {seg['T']:5.0f}K {seg['ps']:5.1f}ps] {lab}", flush=True)

    # ---- observables + e_IS (idempotent: recomputed from the sample trajs) --- #
    print(f"  seed {seed}: computing observables + e_IS ...", flush=True)
    res = _observables(seed, cursor, paths, calc_eis, fmax, p_gpa, t_hold, t_analysis, dt, durations)

    if not res["eis_converged_all"]:
        failed = outdir / f"core_seed{seed}_p{p_gpa:g}GPa.FAILED.json"
        _atomic_write_json(failed, res)
        print(f"  seed {seed}: !! e_IS NOT converged -> {failed.name}; STOPPING (paracetamol mode)")
        return "failed"

    _atomic_write_json(result_json, res)
    # clean the resume scratch for this seed (keep the sample trajs + result JSON)
    for f in ("cursor.json", "forkpoint.traj", "live_parent.traj",
              "live_treated.traj", "live_reference.traj"):
        try:
            (resume_dir / f).unlink()
        except FileNotFoundError:
            pass
    print(f"  seed {seed}: DONE -> {result_json.name}")
    return "done"


def _observables(seed, cursor, paths, calc_eis, fmax, p_gpa, t_hold, t_analysis, dt, durations) -> dict:
    tr_frames = trajutils.read_frames(paths["treated_sample"], start=1)     # drop settling frame
    ref_frames = trajutils.read_frames(paths["reference_sample"], start=1)
    obs_t = P.static_observables(tr_frames, APM, calc_eis=calc_eis, fmax=fmax)
    obs_r = P.static_observables(ref_frames, APM, calc_eis=calc_eis, fmax=fmax)
    conv_all = bool(obs_t.get("e_is_converged_all") and obs_r.get("e_is_converged_all"))

    rho_t, eis_t = obs_t["density_g_cm3"][0], obs_t["e_is_per_atom_eV"][0]
    rho_r, eis_r = obs_r["density_g_cm3"][0], obs_r["e_is_per_atom_eV"][0]
    retained = P.retained_densification(rho_t, rho_r)

    m = cursor["measured"]
    c1 = P.overdensification_drift_control(
        m["rho_fork"]["density"]["mean"], m["rho_ref_p0"]["density"]["mean"],
        m["rho_treated_p0"]["density"]["mean"])

    rho_pool = obs_t["per_frame"]["density_g_cm3"] + obs_r["per_frame"]["density_g_cm3"]
    eis_pool = obs_t["per_frame"]["e_is_per_atom_eV"] + obs_r["per_frame"]["e_is_per_atom_eV"]
    fit = P.eis_vs_density_fit(rho_pool, eis_pool)
    excess = P.eis_excess_delta(eis_t - eis_r, rho_t - rho_r, fit["slope_eV_per_gcm3"])

    scalar_keys = ("density_g_cm3", "cavity_fraction", "voronoi_std_A3",
                   "hbonds_per_mol", "q6_mean", "com_coordination", "e_is_per_atom_eV")
    deltas = P.paired_delta({k: obs_t[k][0] for k in scalar_keys},
                            {k: obs_r[k][0] for k in scalar_keys})

    return {
        "phase": "5-core", "seed": seed, "p_gpa": p_gpa, "t_hold_K": t_hold,
        "t_analysis_K": t_analysis, "dt_fs": dt, "durations": durations,
        "e_is_treated_eV_per_atom": eis_t, "e_is_reference_eV_per_atom": eis_r,
        "delta_e_is_meV_per_atom": 1000.0 * (eis_t - eis_r),
        "rho_treated_150K": rho_t, "rho_reference_150K": rho_r,
        "retained_densification": retained,
        "control1_drift": c1,
        "control2_eis_density": {"fit": fit, "excess": excess},
        "paired_deltas": deltas,
        "measured_at_T_hold": m,
        "observables_treated": obs_t, "observables_reference": obs_r,
        "eis_converged_all": conv_all,
    }


# --------------------------------------------------------------------------- #
# aggregate the 4 pairs (only when all seed JSONs exist)
# --------------------------------------------------------------------------- #
def aggregate(seeds, p_gpa, outdir: Path) -> dict | None:
    jsons = [outdir / f"core_seed{s}_p{p_gpa:g}GPa.json" for s in seeds]
    if not all(j.exists() for j in jsons):
        have = sum(j.exists() for j in jsons)
        print(f"\naggregate: {have}/{len(seeds)} seed JSONs present — not all pairs done yet.")
        return None
    data = [json.loads(j.read_text(encoding="utf-8")) for j in jsons]

    eis_t = [d["e_is_treated_eV_per_atom"] for d in data]
    eis_r = [d["e_is_reference_eV_per_atom"] for d in data]
    rho_t = [d["rho_treated_150K"] for d in data]
    rho_r = [d["rho_reference_150K"] for d in data]
    pd_eis = stats.paired_difference(eis_t, eis_r)      # eV/atom
    pd_rho = stats.paired_difference(rho_t, rho_r)      # g/cm3
    retained_pct = [d["retained_densification"]["percent"] for d in data]
    excess_meV = [1000.0 * d["control2_eis_density"]["excess"]["excess_eV"] for d in data]
    c1_ratio = [d["control1_drift"]["effect_over_drift_ratio"] for d in data]
    c1_trust = [bool(d["control1_drift"]["trustworthy"]) for d in data]

    def _npairs(pd):
        if not np.isfinite(pd.get("std_delta", np.nan)) or pd["mean_delta"] == 0:
            return None
        return stats.n_pairs_for_effect(pd["std_delta"], pd["mean_delta"])

    summary = {
        "phase": "5-core-summary", "p_gpa": p_gpa, "seeds": list(seeds), "n_pairs": len(seeds),
        "delta_e_is": {"mean_meV_per_atom": 1000.0 * pd_eis["mean_delta"],
                       "sem_meV": 1000.0 * pd_eis["sem"], "snr_abs_over_sem": pd_eis["snr"],
                       "dz": pd_eis["dz"], "p_value": pd_eis.get("p_value"),
                       "n_pairs_needed": _npairs(pd_eis)},
        "delta_rho_retained": {"mean_g_cm3": pd_rho["mean_delta"], "sem_g_cm3": pd_rho["sem"],
                               "snr_abs_over_sem": pd_rho["snr"], "dz": pd_rho["dz"],
                               "mean_retained_pct": float(np.mean(retained_pct)),
                               "n_pairs_needed": _npairs(pd_rho)},
        "control2_excess_meV": {"mean": float(np.mean(excess_meV)), "per_seed": excess_meV},
        "control1": {"mean_effect_over_drift": float(np.nanmean(c1_ratio)),
                     "n_trustworthy": int(sum(c1_trust)), "per_seed_ratio": c1_ratio},
        "per_seed": {str(d["seed"]): {"delta_e_is_meV": d["delta_e_is_meV_per_atom"],
                                      "retained_pct": d["retained_densification"]["percent"],
                                      "excess_meV": 1000.0 * d["control2_eis_density"]["excess"]["excess_eV"]}
                     for d in data},
    }
    _atomic_write_json(outdir / "core_summary.json", summary)
    return summary


def _append_prereg_ps(summary: dict) -> None:
    """Append a dated PS-4 with the aggregate to the pre-registration (once)."""
    prereg = ROOT / "runs/phase5/PREREGISTRATION.md"
    if not prereg.exists():
        return
    text = prereg.read_text(encoding="utf-8")
    if "## PS-4 —" in text:
        return
    de = summary["delta_e_is"]; dr = summary["delta_rho_retained"]
    c2 = summary["control2_excess_meV"]; c1 = summary["control1"]
    ps = f"""

---

## PS-4 — Résultat du cœur (Étape A) : 0.8 GPa × {summary['n_pairs']} paires (2026-07-03)

`scripts/phase5_core.py`, seeds {summary['seeds']}, durées de production
(maintien 150 ps, PS-3). Agrégat `runs/phase5/core_summary.json` ; JSON par seed
`runs/phase5/core_seed<seed>_p0.8GPa.json`.

| Observable apparié (traité − réf.) | Moyenne | SEM | \\|δ\\|/SEM | n paires requis |
|---|---|---|---|---|
| **Δe_IS** | {de['mean_meV_per_atom']:+.2f} meV/atome | {de['sem_meV']:.2f} | {de['snr_abs_over_sem']:.2f} | {de['n_pairs_needed']} |
| **Δρ retenue** | {dr['mean_retained_pct']:+.2f} % | — | {dr['snr_abs_over_sem']:.2f} | {dr['n_pairs_needed']} |
| Contrôle n°2 (excès à densité appariée) | {c2['mean']:+.2f} meV/atome | — | — | — |
| Contrôle n°1 (effet/dérive) | {c1['mean_effect_over_drift']:.2f} | — | trustworthy {c1['n_trustworthy']}/{summary['n_pairs']} | — |

**Lecture (à compléter par revue) :** règle d'arrêt du plan §7 — ajouter des seeds
(1005–1008) si **\\|δ\\|/SEM < 2** sur Δe_IS ou Δρ. Contrôle n°2 = le vrai discriminant
d'approfondissement (excès négatif = bassin plus profond à densité appariée).
"""
    prereg.write_text(text + ps, encoding="utf-8")


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 5 core — paired pressure treatment (4 pairs)")
    ap.add_argument("--seeds", default="1001,1002,1003,1004")
    ap.add_argument("--p-gpa", type=float, default=0.8)
    ap.add_argument("--t-hold", type=float, default=350.0)
    ap.add_argument("--t-analysis", type=float, default=150.0)
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--fmax", type=float, default=1e-3)
    ap.add_argument("--ckpt-every-ps", type=float, default=20.0)
    ap.add_argument("--model", default="medium", choices=["small", "medium", "large"])
    ap.add_argument("--no-cueq", action="store_true")
    ap.add_argument("--test", action="store_true", help="tiny durations, 1 seed, separate dir")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    use_cueq = not args.no_cueq
    durations = test_durations() if args.test else production_durations()
    seeds = [1001] if args.test else [int(s) for s in args.seeds.split(",") if s.strip()]
    outdir = ROOT / (args.outdir or ("runs/phase5/_coretest" if args.test else "runs/phase5"))
    outdir.mkdir(parents=True, exist_ok=True)

    print("Phase 5 CORE — paired pressure treatment\n" + "=" * 60)
    print(f"  seeds={seeds}  P={args.p_gpa} GPa  T_hold={args.t_hold} K  cueq={use_cueq}  "
          f"{'[TEST]' if args.test else '[PRODUCTION]'}")
    print(f"  MACE-OFF {args.model} 5A (MD float32, e_IS float64), fmax<={args.fmax}, "
          f"checkpoint every {args.ckpt_every_ps} ps")

    calc_md = make_mace_off_calc(model=args.model, device="cuda", default_dtype="float32", enable_cueq=use_cueq)
    calc_eis = make_mace_off_calc(model=args.model, device="cuda", default_dtype="float64", enable_cueq=use_cueq)

    t0 = time.perf_counter()
    statuses = {}
    for sd in seeds:
        st = process_seed(sd, calc_md, calc_eis, durations, args.p_gpa, args.t_hold,
                          args.t_analysis, args.dt, args.fmax, args.ckpt_every_ps, outdir)
        statuses[sd] = st
        if st == "failed":
            print(f"\nSTOP: seed {sd} failed the e_IS convergence guard. Investigate before continuing.")
            return 3
        if st == "error":
            return 2

    summary = aggregate(seeds, args.p_gpa, outdir)
    if summary is not None:
        if not args.test:                      # never touch the real prereg from a test run
            _append_prereg_ps(summary)
        de = summary["delta_e_is"]; dr = summary["delta_rho_retained"]
        print("\n" + "=" * 60)
        print(f"CORE AGGREGATE ({summary['n_pairs']} pairs @ {args.p_gpa} GPa):")
        print(f"  Delta e_IS       {de['mean_meV_per_atom']:+.2f} +/- {de['sem_meV']:.2f} meV/atom  "
              f"(|d|/SEM {de['snr_abs_over_sem']:.2f}; n needed {de['n_pairs_needed']})")
        print(f"  Delta rho ret.   {dr['mean_retained_pct']:+.2f} %  (|d|/SEM {dr['snr_abs_over_sem']:.2f}; "
              f"n needed {dr['n_pairs_needed']})")
        print(f"  Control#2 excess {summary['control2_excess_meV']['mean']:+.2f} meV/atom")
        print(f"  Control#1 effect/drift {summary['control1']['mean_effect_over_drift']:.2f} "
              f"(trustworthy {summary['control1']['n_trustworthy']}/{summary['n_pairs']})")
        print(f"  -> runs/phase5/core_summary.json  (+ PS-4 in PREREGISTRATION.md)")

    print(f"\nstatuses: {statuses}   wall {(time.perf_counter()-t0)/3600:.2f} h")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
