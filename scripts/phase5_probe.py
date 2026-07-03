"""Phase 5 DEEPENING SONDE — does the glass get DEEPER (not just denser) with more
time under pressure?

The smoke test (scripts/phase5_smoke.py, 2 ps hold) found the pressure-treated glass
is DENSER (+1.66% retained) but NOT deeper: Delta e_IS ~ 0 and the Control #2 excess
at matched density ~ 0, with a POSITIVE e_IS-vs-density slope — the densification read
as mechanical (pushed up the repulsive wall), not relaxation into a lower basin. That
is only a 2 ps hold, though. This sonde asks the decisive follow-up: give the SAME
seed a single LONG hold (~200 ps) at 0.8 GPa and watch whether the inherent-structure
energy drifts DOWN as the hold lengthens.

Design (cheap: ONE run, one branch, no decompression):
  load glass -> equilibrate P=0/T_hold -> compress to 0.8 GPa -> hold ~200 ps, and at
  t_hold checkpoints ~{0, 50, 100, 150, 200} ps take a short micro-sample of a few
  snapshots and compute their inherent structure (cell FIXED at the compressed cell,
  float64) + density. One run therefore yields the whole curves e_IS(t_hold),
  rho(t_hold), and the Control #2 EXCESS(t_hold) = the density-corrected deepening.

What the curve means:
  * e_IS excess trends DOWN with t_hold  -> the glass genuinely deepens under pressure
    (procedural relaxation is real, just needs time) -> a longer core hold is warranted.
  * curve FLAT                            -> no deepening in reach. Two readings: either
    deepening is not accessible, OR 0.8 GPa raises Tg ~80 K (100 K/GPa) so 350 K is
    relatively COLD under pressure (below the shifted Tg ~370-440 K) — a hotter hold
    might be needed. Report both; do not overclaim "impossible".

Convergence guard kept: every inherent-structure relaxation must be converged AND
fmax <= 1e-3, else the run is flagged untrusted (exit 1).

Potential: MACE-OFF medium 5 A (mandatory), cueq everywhere (MD float32, e_IS float64;
validated single-point match). 416 atoms, seed 1001.

Run (repo root, `md` env):  python scripts/phase5_probe.py --seed 1001 --p-gpa 0.8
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

from mdtools import landscape, pressure as P, trajutils  # noqa: E402
from mdtools.crystal import density_g_cm3  # noqa: E402
from mdtools.io_utils import save_run_config  # noqa: E402
from mdtools.md import initialize_velocities  # noqa: E402
from mdtools.potentials import make_mace_off_calc  # noqa: E402
from mdtools.seeds import set_global_seed  # noqa: E402

APM = 26  # sorbitol C6H14O6 -> 416 atoms


def micro_sample_eis(atoms, calc_md, calc_eis, T, p_bar, dt, micro_ps, every_ps, fmax, traj):
    """Advance a short micro-window at (T, p_bar), then e_IS + density per frame.

    Returns (rows, density_mean) where each row has the frame's density and its
    inherent-structure result (cell FIXED at the compressed cell). The e_IS is the
    basin depth of the CURRENT compressed configuration — comparing it across
    checkpoints (density-corrected, Control #2) is the deepening signal.
    """
    rec = P.segment(atoms, T, p_bar, micro_ps, timestep_fs=dt,
                    trajectory=traj, loginterval=P._ps_to_steps(every_ps, dt))
    dens_seg = P.equilibrated_mean(rec, "density_g_cm3", frac=1.0)["mean"]
    frames = trajutils.read_frames(traj, start=1)  # drop the settling frame 0
    rows = []
    for fr in frames:
        if not bool(np.all(fr.pbc)):
            fr.pbc = True
        is_row = landscape.inherent_structure(fr, calc_eis, fmax=fmax)
        rows.append({
            "density_g_cm3": density_g_cm3(fr),
            "e_is_per_atom_eV": is_row["e_is_per_atom_eV"],
            "converged": bool(is_row["converged"]),
            "fmax_final_eV_per_A": is_row["fmax_final_eV_per_A"],
            "conv_ok": P.convergence_ok(is_row, fmax_tol=fmax),
        })
    return rows, dens_seg


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 5 deepening sonde (single long hold)")
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--glass", default=None)
    ap.add_argument("--p-gpa", type=float, default=0.8)
    ap.add_argument("--t-hold", type=float, default=350.0)
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--prefork-ps", type=float, default=5.0)
    ap.add_argument("--compress-ps", type=float, default=10.0)
    ap.add_argument("--checkpoints", default="0,50,100,150,200",
                    help="cumulative hold times (ps) at which to sample e_IS")
    ap.add_argument("--micro-ps", type=float, default=6.0, help="micro-sample window per checkpoint")
    ap.add_argument("--micro-every-ps", type=float, default=2.0, help="snapshot spacing in the window")
    ap.add_argument("--model", default="medium", choices=["small", "medium", "large"])
    ap.add_argument("--no-cueq", action="store_true", help="disable cueq (fallback)")
    ap.add_argument("--fmax", type=float, default=1e-3)
    ap.add_argument("--outdir", default="runs/phase5")
    args = ap.parse_args()

    use_cueq = not args.no_cueq
    p_target_bar = args.p_gpa * P.GPA_TO_BAR
    checkpoints = [float(x) for x in args.checkpoints.split(",") if x.strip()]
    glass_path = Path(args.glass) if args.glass else ROOT / f"runs/phase3e/sorbitol_glass_seed{args.seed}.xyz"
    outdir = ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    tag = f"probe_seed{args.seed}_p{args.p_gpa:g}GPa"
    if not glass_path.exists():
        print(f"ERROR: glass not found: {glass_path}"); return 2

    set_global_seed(args.seed)
    print("\nPhase 5 DEEPENING SONDE — single long hold under pressure\n" + "=" * 62)
    print(f"  seed={args.seed}  glass={glass_path.name}  P={args.p_gpa} GPa  T_hold={args.t_hold} K")
    print(f"  checkpoints (ps hold): {checkpoints}  micro-sample {args.micro_ps} ps / {args.micro_every_ps} ps")
    print(f"  MACE-OFF {args.model} 5A  cueq={use_cueq}  (MD float32, e_IS float64)")

    calc_md = make_mace_off_calc(model=args.model, device="cuda", default_dtype="float32", enable_cueq=use_cueq)
    calc_eis = make_mace_off_calc(model=args.model, device="cuda", default_dtype="float64", enable_cueq=use_cueq)

    atoms = read(str(glass_path)); atoms.pbc = True; atoms.calc = calc_md
    initialize_velocities(atoms, temperature_K=args.t_hold, seed=args.seed)
    t0 = time.perf_counter()

    print(f"\n[1] equilibrate {args.prefork_ps} ps @ P=0, {args.t_hold} K ...", flush=True)
    P.segment(atoms, args.t_hold, 1.0, args.prefork_ps, timestep_fs=args.dt)

    print(f"[2] compress P=0 -> {args.p_gpa} GPa over {args.compress_ps} ps ...", flush=True)
    P.ramp_pressure(atoms, args.t_hold, 1.0, p_target_bar, args.compress_ps, timestep_fs=args.dt)

    # ---- long hold, sampling e_IS at each cumulative checkpoint ---------------
    print(f"[3] hold @ {args.p_gpa} GPa, sampling e_IS at checkpoints ...", flush=True)
    per_ckpt = []
    all_rho, all_eis = [], []
    t_prev = 0.0
    any_unconverged = False
    for ck in checkpoints:
        # advance the plain-hold gap to this checkpoint, reserving the micro window
        # (the previous checkpoint already spent one micro window of hold time)
        gap = ck - t_prev
        advance = gap - args.micro_ps if gap > args.micro_ps else gap
        if advance > 0:
            P.segment(atoms, args.t_hold, p_target_bar, advance, timestep_fs=args.dt)
        traj = str(outdir / f"{tag}_ck{int(ck)}.traj")
        rows, dens_seg = micro_sample_eis(atoms, calc_md, calc_eis, args.t_hold, p_target_bar,
                                          args.dt, args.micro_ps, args.micro_every_ps, args.fmax, traj)
        eis_vals = np.array([r["e_is_per_atom_eV"] for r in rows], float)
        rho_vals = np.array([r["density_g_cm3"] for r in rows], float)
        conv_all = all(r["conv_ok"] for r in rows)
        any_unconverged = any_unconverged or (not conv_all)
        all_rho.extend(rho_vals.tolist()); all_eis.extend(eis_vals.tolist())
        eis_m, eis_s = P.msem(eis_vals); rho_m, rho_s = P.msem(rho_vals)
        per_ckpt.append({"t_hold_ps": ck, "e_is_per_atom_eV": (eis_m, eis_s),
                         "density_g_cm3": (rho_m, rho_s), "n_frames": len(rows),
                         "conv_all": conv_all,
                         "fmax": [r["fmax_final_eV_per_A"] for r in rows]})
        print(f"    t_hold={ck:5.0f} ps  rho={rho_m:.4f}  e_IS={1000*eis_m:.2f}+/-{1000*eis_s:.2f} meV/atom  "
              f"conv_all={conv_all}", flush=True)
        t_prev = ck

    # ---- curves relative to the FIRST checkpoint (t_hold baseline) ------------
    e0 = per_ckpt[0]["e_is_per_atom_eV"][0]
    r0 = per_ckpt[0]["density_g_cm3"][0]
    fit = P.eis_vs_density_fit(all_rho, all_eis)   # Control #2 pooled slope
    curve = []
    for c in per_ckpt:
        d_eis = c["e_is_per_atom_eV"][0] - e0
        d_rho = c["density_g_cm3"][0] - r0
        ex = P.eis_excess_delta(d_eis, d_rho, fit["slope_eV_per_gcm3"])
        curve.append({"t_hold_ps": c["t_hold_ps"],
                      "delta_e_is_meV": 1000 * d_eis,
                      "delta_rho_g_cm3": d_rho,
                      "excess_meV": 1000 * ex["excess_eV"]})

    wall = time.perf_counter() - t0
    print("\n" + "=" * 62)
    print("DEEPENING CURVE (relative to first checkpoint):")
    print(f"  e_IS(rho) slope {fit['slope_eV_per_gcm3']:.4f} eV/(g/cm3)  (R2 {fit['r2']:.2f}, n {fit['n']})")
    print(f"  {'t_hold':>7} {'d_rho':>9} {'d_e_IS':>10} {'excess':>10}")
    for c in curve:
        print(f"  {c['t_hold_ps']:7.0f} {c['delta_rho_g_cm3']:+9.4f} "
              f"{c['delta_e_is_meV']:+9.2f}m {c['excess_meV']:+9.2f}m")
    if any_unconverged:
        print("  !! WARNING: an e_IS relaxation did NOT converge — curve UNTRUSTED.")
    print(f"  wall {wall/60:.1f} min  (cueq={use_cueq})")

    result = {"phase": "5-probe", "seed": args.seed, "glass": str(glass_path),
              "config": vars(args), "cueq": use_cueq, "p_target_bar": p_target_bar,
              "per_checkpoint": per_ckpt, "control2_fit": fit, "curve": curve,
              "eis_all_converged": (not any_unconverged), "wall_s": wall}
    save_run_config(outdir / f"{tag}.json", result)
    print(f"  saved -> {outdir / f'{tag}.json'}")

    # ---- figure ---------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        t = [c["t_hold_ps"] for c in curve]
        d_eis = [c["delta_e_is_meV"] for c in curve]
        excess = [c["excess_meV"] for c in curve]
        d_rho = [100 * c["delta_rho_g_cm3"] / r0 for c in curve]  # % vs baseline
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
        ax[0].axhline(0, color="k", lw=0.7, alpha=0.6)
        ax[0].plot(t, d_eis, "-o", color="#1f77b4", label=r"$\Delta e_{IS}$ (raw)")
        ax[0].plot(t, excess, "-s", color="#d62728", label=r"excess (density-corrected)")
        ax[0].set_xlabel("hold time under 0.8 GPa (ps)")
        ax[0].set_ylabel(r"$\Delta e_{IS}$ vs baseline (meV/atom)")
        ax[0].set_title("Deepening probe: does e_IS drift down?")
        ax[0].legend(fontsize=8); ax[0].grid(True, alpha=0.25)
        ax[1].plot(t, d_rho, "-o", color="#2ca02c")
        ax[1].set_xlabel("hold time under 0.8 GPa (ps)")
        ax[1].set_ylabel(r"$\Delta\rho$ vs baseline (%)")
        ax[1].set_title("Densification (creep) during the hold")
        ax[1].grid(True, alpha=0.25)
        fig.suptitle(f"Phase 5 deepening sonde — seed {args.seed}, 0.8 GPa, {args.t_hold:.0f} K", fontsize=12)
        fig.tight_layout()
        figdir = ROOT / "figures" / "phase5"; figdir.mkdir(parents=True, exist_ok=True)
        fig.savefig(figdir / "phase5_probe_deepening.png", dpi=140)
        plt.close(fig)
        print(f"  figure -> figures/phase5/phase5_probe_deepening.png")
    except Exception as ex:  # noqa: BLE001
        print(f"  (plot skipped: {ex})")

    print("=" * 62)
    return 0 if not any_unconverged else 1


if __name__ == "__main__":
    raise SystemExit(main())
