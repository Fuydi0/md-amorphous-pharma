"""Phase 5 SMOKE TEST — one paired same-seed pressure treatment, full cycle, SHORT holds.

Purpose (NOT production, NOT statistics):
  (a) prove the end-to-end plumbing works — fork one equilibrated glass into a
      reference (P=0) and a treated (compress -> hold -> decompress -> re-equilibrate)
      branch, cool both identically, sample decorrelated frames, and compute the
      paired reduced-strain observables + Control #1 (over-densification drift) and
      Control #2 (e_IS-vs-density decoupling) straight from the run output;
  (b) get an early look at whether an effect even appears (treated denser / lower
      e_IS than the matched reference) at the thesis pressure.

It deliberately uses SHORT holds so it is cheap. The numbers it prints are a
plumbing check and a smell test, not a result — the pre-registration (runs/phase5/
PREREGISTRATION.md) fixes the production durations, ladder and n-pairs.

CRITICAL guard: every inherent-structure relaxation is checked for genuine
convergence (converged flag AND fmax <= tol). An under-converged relaxation that
returns a pretty number is the known failure mode (memory: mace-off-paracetamol-
accuracy) — this script logs the convergence of every e_IS and refuses to trust the
run if any fail.

Potential: MACE-OFF medium, 5 A cutoff (MANDATORY — same PES as e_IS and P5b).
MD in float32 (production-representative, VRAM-light); e_IS in float64 (landscape
requirement). 416 atoms.

Run (repo root, inside the `md` env) — ONLY after the pre-registration is approved:
    python scripts/phase5_smoke.py --seed 1001 --p-gpa 0.8 --t-hold 350

NOTE: this is a GPU run (~1-3 h even with short holds). Do not launch it as part of
the preparation pass; it is here for review first.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ase.io import read  # noqa: E402

from mdtools import pressure as P  # noqa: E402
from mdtools import trajutils  # noqa: E402
from mdtools.crystal import density_g_cm3  # noqa: E402
from mdtools.io_utils import save_run_config  # noqa: E402
from mdtools.md import initialize_velocities  # noqa: E402
from mdtools.potentials import make_mace_off_calc  # noqa: E402
from mdtools.seeds import set_global_seed  # noqa: E402

APM = 26  # sorbitol C6H14O6, 16 molecules -> 416 atoms


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 5 paired pressure-treatment smoke test")
    ap.add_argument("--seed", type=int, default=1001, help="RNG seed (fixed & recorded)")
    ap.add_argument("--glass", default=None,
                    help="input glass .xyz (default: runs/phase3e/sorbitol_glass_seed<seed>.xyz)")
    ap.add_argument("--p-gpa", type=float, default=0.8, help="treatment pressure (GPa); 0.8 = thesis press")
    ap.add_argument("--t-hold", type=float, default=350.0, help="hold T (K), near-but-below MD Tg")
    ap.add_argument("--t-analysis", type=float, default=150.0, help="common analysis T (K)")
    ap.add_argument("--dt", type=float, default=0.5, help="timestep (fs)")
    # SHORT smoke durations (ps) — production values live in the pre-registration.
    ap.add_argument("--prefork-ps", type=float, default=2.0)
    ap.add_argument("--compress-ps", type=float, default=1.0)
    ap.add_argument("--hold-ps", type=float, default=2.0)
    ap.add_argument("--decompress-ps", type=float, default=1.0)
    ap.add_argument("--reequil-ps", type=float, default=2.0)
    ap.add_argument("--cool-ps", type=float, default=1.5)
    ap.add_argument("--sample-ps", type=float, default=3.0)
    ap.add_argument("--snapshot-ps", type=float, default=1.0)
    ap.add_argument("--model", default="medium", choices=["small", "medium", "large"])
    ap.add_argument("--mace-dtype", default="float32", choices=["float32", "float64"],
                    help="dtype for the MD calculator (e_IS always uses float64)")
    ap.add_argument("--cueq", action="store_true", help="enable cuEquivariance (production flag)")
    ap.add_argument("--fmax", type=float, default=1e-3, help="e_IS convergence tolerance (eV/A)")
    ap.add_argument("--outdir", default="runs/phase5")
    args = ap.parse_args()

    p_target_bar = args.p_gpa * P.GPA_TO_BAR
    glass_path = Path(args.glass) if args.glass else ROOT / f"runs/phase3e/sorbitol_glass_seed{args.seed}.xyz"
    outdir = ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    tag = f"smoke_seed{args.seed}_p{args.p_gpa:g}GPa"

    if not glass_path.exists():
        print(f"ERROR: glass not found: {glass_path}")
        return 2

    set_global_seed(args.seed)
    print("\nPhase 5 SMOKE TEST — paired pressure treatment\n" + "=" * 60)
    print(f"  seed={args.seed}  glass={glass_path.name}")
    print(f"  P_treat={args.p_gpa} GPa ({p_target_bar:.0f} bar)  T_hold={args.t_hold} K  "
          f"T_analysis={args.t_analysis} K  dt={args.dt} fs")
    print(f"  MACE-OFF {args.model} 5A  MD dtype={args.mace_dtype}  cueq={args.cueq}  (e_IS: float64)")

    calc_md = make_mace_off_calc(model=args.model, device="cuda",
                                 default_dtype=args.mace_dtype, enable_cueq=args.cueq)

    # ---- load glass, equilibrate at P=0, T_hold (pre-fork) --------------------
    atoms = read(str(glass_path))
    atoms.pbc = True
    atoms.calc = calc_md
    initialize_velocities(atoms, temperature_K=args.t_hold, seed=args.seed)
    t0 = time.perf_counter()
    print(f"\n[1] pre-fork equilibration {args.prefork_ps} ps @ P=0, {args.t_hold} K ...", flush=True)
    prefork = P.segment(atoms, args.t_hold, 1.0, args.prefork_ps, timestep_fs=args.dt)
    rho_fork = P.equilibrated_mean(prefork, "density_g_cm3")["mean"]
    print(f"    density at fork = {rho_fork:.4f} g/cm3")

    # ---- fork: independent copies (both keep the same PES calculator) ----------
    treated_atoms = atoms.copy(); treated_atoms.calc = calc_md
    reference_atoms = atoms.copy(); reference_atoms.calc = calc_md

    # ---- treated branch --------------------------------------------------------
    print(f"\n[2] TREATED: compress->hold->decompress->reequil "
          f"({args.compress_ps}/{args.hold_ps}/{args.decompress_ps}/{args.reequil_ps} ps) ...", flush=True)
    tr = P.pressure_treatment(
        treated_atoms, args.t_hold, p_target_bar, timestep_fs=args.dt,
        compress_ps=args.compress_ps, hold_ps=args.hold_ps,
        decompress_ps=args.decompress_ps, reequil_ps=args.reequil_ps)
    rho_treated_p0 = P.equilibrated_mean(tr["recorders"]["reequil"], "density_g_cm3")["mean"]
    rho_hold = P.equilibrated_mean(tr["recorders"]["hold"], "density_g_cm3")["mean"]
    p_hold = P.equilibrated_mean(tr["recorders"]["hold"], "pressure_bar")["mean"]
    print(f"    density under load = {rho_hold:.4f} (P_meas={p_hold:.0f} bar);  "
          f"retained @P=0 = {rho_treated_p0:.4f}")

    # ---- reference branch (matched wall-time at P=0) ---------------------------
    print(f"\n[3] REFERENCE: hold {tr['total_ps']:.1f} ps @ P=0, {args.t_hold} K (matched) ...", flush=True)
    ref = P.reference_branch(reference_atoms, args.t_hold, tr["total_ps"], timestep_fs=args.dt)
    rho_ref_p0 = P.equilibrated_mean(ref["recorders"]["hold_p0"], "density_g_cm3")["mean"]
    print(f"    reference density @P=0 = {rho_ref_p0:.4f}")

    # ---- cool BOTH identically to analysis T, sample decorrelated frames -------
    print(f"\n[4] cool both to {args.t_analysis} K and sample "
          f"(every {args.snapshot_ps} ps over {args.sample_ps} ps) ...", flush=True)
    tr_traj = str(outdir / f"{tag}_treated.traj")
    ref_traj = str(outdir / f"{tag}_reference.traj")
    P.cool_and_snapshot(treated_atoms, args.t_hold, args.t_analysis, timestep_fs=args.dt,
                        cool_ps=args.cool_ps, sample_ps=args.sample_ps,
                        snapshot_every_ps=args.snapshot_ps, trajectory=tr_traj)
    P.cool_and_snapshot(reference_atoms, args.t_hold, args.t_analysis, timestep_fs=args.dt,
                        cool_ps=args.cool_ps, sample_ps=args.sample_ps,
                        snapshot_every_ps=args.snapshot_ps, trajectory=ref_traj)

    # ---- observables (drop frame 0 of each as still-settling) ------------------
    print("\n[5] observables (CPU) + e_IS ensemble (float64/MACE) ...", flush=True)
    calc_eis = make_mace_off_calc(model=args.model, device="cuda", default_dtype="float64",
                                  enable_cueq=args.cueq)
    tr_frames = trajutils.read_frames(tr_traj, start=1)
    ref_frames = trajutils.read_frames(ref_traj, start=1)
    obs_t = P.static_observables(tr_frames, APM, calc_eis=calc_eis, fmax=args.fmax)
    obs_r = P.static_observables(ref_frames, APM, calc_eis=calc_eis, fmax=args.fmax)

    # ---- convergence guard -----------------------------------------------------
    conv_ok = obs_t.get("e_is_converged_all", False) and obs_r.get("e_is_converged_all", False)
    print(f"    e_IS convergence: treated all={obs_t['e_is_converged_all']} "
          f"(fmax {['%.1e' % f for f in obs_t['per_frame']['e_is_fmax_eV_per_A']]}), "
          f"reference all={obs_r['e_is_converged_all']}")
    if not conv_ok:
        print("    !! WARNING: at least one e_IS relaxation did NOT converge — numbers below are UNTRUSTED.")

    # ---- paired reduced-strain deltas + controls -------------------------------
    rho_t = obs_t["density_g_cm3"][0]
    rho_r = obs_r["density_g_cm3"][0]
    eis_t = obs_t["e_is_per_atom_eV"][0]
    eis_r = obs_r["e_is_per_atom_eV"][0]

    retained = P.retained_densification(rho_t, rho_r)
    c1 = P.overdensification_drift_control(rho_fork, rho_ref_p0, rho_treated_p0)

    # Control #2: pool per-frame (rho, e_IS) from BOTH branches, fit e_IS(rho).
    rho_pool = obs_t["per_frame"]["density_g_cm3"] + obs_r["per_frame"]["density_g_cm3"]
    eis_pool = obs_t["per_frame"]["e_is_per_atom_eV"] + obs_r["per_frame"]["e_is_per_atom_eV"]
    fit = P.eis_vs_density_fit(rho_pool, eis_pool)
    excess = P.eis_excess_delta(eis_t - eis_r, rho_t - rho_r, fit["slope_eV_per_gcm3"])

    scalar_t = {k: obs_t[k][0] for k in ("density_g_cm3", "cavity_fraction", "voronoi_std_A3",
                                         "hbonds_per_mol", "q6_mean", "com_coordination",
                                         "e_is_per_atom_eV")}
    scalar_r = {k: obs_r[k][0] for k in scalar_t}
    deltas = P.paired_delta(scalar_t, scalar_r)

    wall = time.perf_counter() - t0

    # ---- report ---------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PAIRED RESULT (treated - reference), reduced strain:")
    print(f"  retained densification  {retained['percent']:+.2f}%  "
          f"(rho_t {rho_t:.4f} / rho_r {rho_r:.4f})")
    print(f"  Delta e_IS              {1000*deltas['e_is_per_atom_eV']:+.2f} meV/atom")
    print(f"  Delta cavity fraction   {deltas['cavity_fraction']:+.5f}")
    print(f"  Delta voronoi std       {deltas['voronoi_std_A3']:+.3f} A3")
    print(f"  Delta H-bonds/mol       {deltas['hbonds_per_mol']:+.3f}")
    print(f"  Delta q6                {deltas['q6_mean']:+.4f}")
    print(f"  Delta COM coordination  {deltas['com_coordination']:+.3f}")
    print("\nControl #1 (over-densification drift):")
    print(f"  reference self-drift {c1['reference_self_drift_g_cm3']:+.4f} g/cm3, "
          f"treated effect {c1['treated_effect_g_cm3']:+.4f}, ratio {c1['effect_over_drift_ratio']:.2f}, "
          f"trustworthy={c1['trustworthy']}")
    print("Control #2 (e_IS vs density):")
    print(f"  e_IS(rho) slope {fit['slope_eV_per_gcm3']:.4f} eV/(g/cm3) (R2 {fit['r2']:.2f}, n {fit['n']}); "
          f"Delta e_IS total {1000*excess['delta_e_is_eV']:+.2f}, density-explained "
          f"{1000*excess['density_explained_eV']:+.2f}, EXCESS {1000*excess['excess_eV']:+.2f} meV/atom")
    print(f"\n  (smoke: 1 pair, short holds — plumbing + smell test only, NOT a result)")
    print(f"  wall {wall/60:.1f} min")

    # ---- save full config + results -------------------------------------------
    result = {
        "phase": "5-smoke", "seed": args.seed, "glass": str(glass_path),
        "config": vars(args), "p_target_bar": p_target_bar,
        "rho_at_fork": rho_fork, "rho_under_load": rho_hold, "p_under_load_bar": p_hold,
        "rho_treated_reequil_p0": rho_treated_p0, "rho_reference_p0": rho_ref_p0,
        "treated_total_ps": tr["total_ps"],
        "observables_treated": obs_t, "observables_reference": obs_r,
        "retained_densification": retained,
        "paired_deltas": deltas,
        "control1_drift": c1,
        "control2_eis_density": {"fit": fit, "excess": excess},
        "eis_converged_all": conv_ok,
        "wall_s": wall,
    }
    outpath = outdir / f"{tag}.json"
    save_run_config(outpath, result)
    print(f"  saved -> {outpath}")
    print("=" * 60)
    return 0 if conv_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
