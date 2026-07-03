"""Phase 3c - cooling-rate ladder: quench the SAME liquid at several rates and
extrapolate Tg toward the experimental rate.

Motivation (see CLAUDE.md gotchas + Phase 3b): a single MD quench overestimates Tg
because it cools ~1e14x faster than a calorimeter. The fix the literature uses is
to quench the *same* equilibrated liquid at a ladder of rates, fit Tg(rate), and
extrapolate to the experimental rate. This script automates that:

    python scripts/phase3c_quench_ladder.py --rates 100,40,20,10,5

For each rate it re-loads the equilibrated 500 K liquid, re-draws velocities (same
seed, so the ONLY thing that changes between rates is the cooling rate), quenches
under NPT recording energy/density vs T, and locates Tg by both the energy-T and
density-T methods. Then it fits Tg(log rate) with a linear and a VFT-saturation
model and extrapolates to ``--rate-exp-K-min`` (default 10 K/min).

Wall-clock scales as 1/rate (slower quench = more steps). The default 5-rate
ladder on ~400 atoms is a multi-hour run; do a quick plumbing check first, e.g.
``--rates 200,150,100 --dT 25 --outdir runs/phase3c_smoke``.

PRIMARY result = the energy-T fit (density-T carries MACE's over-density bias and
is noisier on small systems). Treat the extrapolated number as bracketed
(linear = lower bound, VFT = principled), not exact; the per-rate Tg and the slope
dTg/dlog(rate) are the solid deliverables.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mdtools.crystal import density_g_cm3  # noqa: E402
from mdtools.environment import print_gpu_report  # noqa: E402
from mdtools.io_utils import save_run_config  # noqa: E402
from mdtools.md import initialize_velocities, run_quench  # noqa: E402
from mdtools.potentials import make_mace_off_calc  # noqa: E402
from mdtools.seeds import set_global_seed  # noqa: E402
from mdtools.tg import (  # noqa: E402
    analyze_tg_rate,
    estimate_tg,
    plot_tg_vs_rate,
    rate_K_per_ps_from_K_per_min,
)


def _rate_label(rate: float) -> str:
    """Filesystem-safe rate tag, e.g. 2.5 -> 'r2p5', 40.0 -> 'r40'."""
    s = f"{rate:g}".replace(".", "p")
    return f"r{s}"


def main() -> int:
    p = argparse.ArgumentParser(description="Phase 3c cooling-rate ladder + Tg extrapolation")
    p.add_argument("--in-xyz", default="runs/phase3/sorbitol_liquid_500K_equil.xyz")
    p.add_argument("--name", default="sorbitol")
    p.add_argument("--rates", default="200,100,50,20,10",
                   help="comma-separated cooling rates in K/ps (fast->slow). Wide "
                        "window improves the fit; fast rates are cheap, slow ones "
                        "cost ~1/rate. Add 5 or 2.5 for a slower anchor (+hours).")
    p.add_argument("--t-start", type=float, default=500.0)
    p.add_argument("--t-end", type=float, default=150.0)
    p.add_argument("--dT", type=float, default=10.0)
    p.add_argument("--pressure", type=float, default=1.0)
    p.add_argument("--timestep", type=float, default=0.5)
    p.add_argument("--model", default="medium", choices=["small", "medium", "large"])
    p.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--tg-exp", type=float, default=270.0, help="experimental Tg (K) for reference")
    p.add_argument("--rate-exp-K-min", type=float, default=10.0,
                   help="experimental cooling rate (K/min) to extrapolate to")
    p.add_argument("--outdir", default="runs/phase3c")
    args = p.parse_args()

    from ase.io import read, write

    rates = [float(x) for x in args.rates.split(",") if x.strip()]
    seed = set_global_seed(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    print_gpu_report()

    rate_exp = rate_K_per_ps_from_K_per_min(args.rate_exp_K_min)
    print(f"\nLadder rates (K/ps): {rates}")
    print(f"Extrapolation target: {args.rate_exp_K_min} K/min = {rate_exp:.3e} K/ps")
    print(f"Reference experimental Tg: {args.tg_exp:.0f} K\n")

    # Build the MACE calculator ONCE and reuse across rates (avoids reloading the
    # model 5x and keeps VRAM flat -- only one quench is ever live at a time).
    calc = make_mace_off_calc(model=args.model, device="cuda", default_dtype=args.dtype)

    per_rate: list[dict] = []
    keys = ["T_set", "T_K", "density_g_cm3", "epot_eV", "epot_per_atom"]

    for rate in rates:
        tag = _rate_label(rate)
        # Fresh, identical starting liquid for every rate (independent cooling
        # histories from the same equilibrated ensemble).
        atoms = read(args.in_xyz)
        atoms.pbc = True
        atoms.calc = calc
        initialize_velocities(atoms, temperature_K=args.t_start, seed=seed)
        rho0 = density_g_cm3(atoms)

        n_plateau = int(round((args.t_start - args.t_end) / args.dT)) + 1
        seg_steps = max(1, int(round((args.dT / rate) * 1000.0 / args.timestep)))
        print(f"=== {tag}: quench {args.t_start:.0f}->{args.t_end:.0f} K @ {rate:g} K/ps "
              f"({n_plateau} plateaus x {seg_steps} steps, rho0={rho0:.4f}) ===")

        t0 = time.perf_counter()
        rows = run_quench(
            atoms,
            T_start=args.t_start, T_end=args.t_end, dT=args.dT, rate_K_per_ps=rate,
            pressure_bar=args.pressure, timestep_fs=args.timestep,
            trajectory=str(outdir / f"{args.name}_quench_{tag}.traj"), loginterval=20,
        )
        dt_wall = time.perf_counter() - t0

        temps = [r["T_set"] for r in rows]
        dens = [r["density_g_cm3"] for r in rows]
        epa = [r["epot_per_atom"] for r in rows]
        tg_e, _, _ = estimate_tg(temps, epa)
        tg_rho, _, _ = estimate_tg(temps, dens)

        with open(outdir / f"{args.name}_quench_{tag}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: r[k] for k in keys})
        write(outdir / f"{args.name}_glass_{tag}.xyz", atoms)

        print(f"    Tg(energy)={tg_e if tg_e is None else round(tg_e)} K  "
              f"Tg(density)={tg_rho if tg_rho is None else round(tg_rho)} K  "
              f"glass_rho={dens[-1]:.4f}  ({dt_wall:.0f} s wall)")

        per_rate.append({
            "rate_K_per_ps": rate, "tag": tag,
            "tg_energy_K": tg_e, "tg_density_K": tg_rho,
            "liquid_density": dens[0], "glass_density": dens[-1],
            "n_T_points": len(temps), "seg_steps": seg_steps, "wall_s": dt_wall,
            "temps": temps, "epot_per_atom": epa, "density_g_cm3": dens,
        })

    # ---- fit + extrapolate (energy primary, density for comparison) ----
    def _clean(key):
        rr, tt = [], []
        for d in per_rate:
            if d[key] is not None:
                rr.append(d["rate_K_per_ps"])
                tt.append(d[key])
        return rr, tt

    re_e, tg_e_vals = _clean("tg_energy_K")
    re_d, tg_d_vals = _clean("tg_density_K")

    ana_e = analyze_tg_rate(re_e, tg_e_vals, rate_exp, args.tg_exp) if len(re_e) >= 3 else None
    ana_d = analyze_tg_rate(re_d, tg_d_vals, rate_exp, args.tg_exp) if len(re_d) >= 3 else None

    print("\n=== Tg(rate) extrapolation ===")
    if ana_e:
        lf = ana_e["linear_fit"]
        # The slope is the ROBUST, headline result (rate-sensitivity ~ fragility).
        print(f"  ENERGY-Tg slope : {lf['slope_K_per_decade']:.1f} K/decade (R^2={lf['r2']:.3f})  [robust]")
        if ana_e["tg_extrap_vft_K"] is not None:
            print(f"  VFT extrapolation -> {ana_e['tg_extrap_vft_K']:.0f} K "
                  f"(T0={ana_e['vft_fit']['T0_K']:.0f} K; resid {ana_e['resid_vft_K']:+.0f} K vs expt {args.tg_exp:.0f} K)  [estimate]")
        else:
            print("  VFT fit unavailable (need >=3 clean points / physical branch)")
        # Linear extrapolation over ~14 decades is unphysical (can go < 0 K); shown
        # only to make the case for the saturating VFT form.
        print(f"  linear extrapolation -> {ana_e['tg_extrap_linear_K']:.0f} K  "
              f"[illustrative only: linear must saturate over this range]")
    else:
        print("  ENERGY-Tg : need >=3 rates with a located Tg to fit")
    if ana_d:
        print(f"  DENSITY-Tg: slope {ana_d['linear_fit']['slope_K_per_decade']:.1f} K/decade "
              f"(noisier; over-density bias)")

    result = {
        "phase": "3c", "name": args.name, "seed": seed,
        "model": args.model, "dtype": args.dtype,
        "t_start_K": args.t_start, "t_end_K": args.t_end, "dT": args.dT,
        "pressure_bar": args.pressure, "timestep_fs": args.timestep,
        "rates_K_per_ps": rates, "rate_exp_K_per_ps": rate_exp,
        "rate_exp_K_min": args.rate_exp_K_min, "tg_exp_K": args.tg_exp,
        "n_atoms": len(read(args.in_xyz)),
        "per_rate": [{k: v for k, v in d.items()
                      if k not in ("temps", "epot_per_atom", "density_g_cm3")}
                     for d in per_rate],
        "analysis_energy": ana_e, "analysis_density": ana_d,
    }
    save_run_config(outdir / f"{args.name}_ladder.json", result)

    # Tidy ladder CSV (one row per rate) for quick inspection / re-fitting.
    with open(outdir / f"{args.name}_ladder.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["rate_K_per_ps", "tg_energy_K", "tg_density_K",
                                           "glass_density", "wall_s"])
        w.writeheader()
        for d in per_rate:
            w.writerow({k: d[k] for k in ["rate_K_per_ps", "tg_energy_K", "tg_density_K",
                                          "glass_density", "wall_s"]})

    # ---- figures ----
    try:
        fig_path = plot_tg_vs_rate(
            [d["rate_K_per_ps"] for d in per_rate],
            [d["tg_energy_K"] for d in per_rate],
            [d["tg_density_K"] for d in per_rate],
            ana_e, ana_d, rate_exp, args.tg_exp,
            out_path=Path("figures/phase3") / f"phase3c_{args.name}_tg_vs_rate.png",
            title=f"{args.name}: Tg vs cooling rate (extrapolation to expt)",
        )
        print(f"\nPlot -> {fig_path}")
    except Exception as ex:  # noqa: BLE001
        print(f"  (Tg-vs-rate plot skipped: {ex})")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.5, 5))
        cmap = plt.get_cmap("viridis")
        for i, d in enumerate(per_rate):
            c = cmap(i / max(1, len(per_rate) - 1))
            ax.plot(d["temps"], d["epot_per_atom"], "o-", ms=2.5, lw=0.8, color=c,
                    label=f"{d['rate_K_per_ps']:g} K/ps")
        ax.set_xlabel("T (K)")
        ax.set_ylabel("potential energy (eV/atom)")
        ax.set_title(f"{args.name}: energy-T quench curves per rate")
        ax.invert_xaxis()
        ax.legend(fontsize=8)
        figdir = Path("figures/phase3")
        figdir.mkdir(exist_ok=True)
        fig.tight_layout()
        fig.savefig(figdir / f"phase3c_{args.name}_energy_curves.png", dpi=120)
        plt.close(fig)
        print(f"Plot -> figures/phase3/phase3c_{args.name}_energy_curves.png")
    except Exception as ex:  # noqa: BLE001
        print(f"  (energy-curves plot skipped: {ex})")

    print(f"\nLadder saved -> {outdir}/{args.name}_ladder.json (+ per-rate CSV/traj/xyz)")
    print("Phase 3c OK. Re-fit/replot offline with scripts/phase3d_fit_tg_rate.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
