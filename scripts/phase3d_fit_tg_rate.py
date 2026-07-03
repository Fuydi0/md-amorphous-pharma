"""Phase 3d - re-extract Tg from the saved quench curves and fit Tg(cooling-rate),
OFFLINE (no GPU, pure numpy).

The expensive part (the MD quenches) is done in Phase 3c, which saves the raw
energy/density-vs-T curve for every rate as ``<name>_quench_<tag>.csv``. This
script re-reads those curves and re-locates Tg with the *hardened* estimator
(intersection bounded to the quench window + a minimum slope-contrast, so a
near-linear / noisy curve returns "undetectable" instead of an absurd 972 K).
It also flags rates whose per-temperature hold is too short to equilibrate
(``plateau_ps = dT / rate``), and fits Tg(rate) on the RELIABLE subset only.

    python scripts/phase3d_fit_tg_rate.py --ladder runs/phase3c/sorbitol_ladder.json
    python scripts/phase3d_fit_tg_rate.py --use energy --contrast 0.2 --min-plateau-ps 0.5

Why this matters (see Phase 3c findings): on ~400 atoms the enthalpic kink is weak
and fast quenches under-equilibrate, so the live per-rate Tg printed by 3c is
unreliable. Tg extraction is cheap, so we iterate it here without re-running MD.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mdtools.io_utils import save_run_config  # noqa: E402
from mdtools.tg import (  # noqa: E402
    analyze_tg_rate,
    estimate_tg,
    plot_tg_vs_rate,
    rate_K_per_ps_from_K_per_min,
)


def _read_curve(csv_path: Path):
    T, rho, epa = [], [], []
    with open(csv_path) as fh:
        for r in csv.DictReader(fh):
            T.append(float(r["T_set"]))
            rho.append(float(r["density_g_cm3"]))
            epa.append(float(r["epot_per_atom"]))
    return T, rho, epa


def main() -> int:
    p = argparse.ArgumentParser(description="Re-extract + fit Tg(rate) from Phase 3c curves")
    p.add_argument("--ladder", default="runs/phase3c/sorbitol_ladder.json")
    p.add_argument("--tg-exp", type=float, default=None)
    p.add_argument("--rate-exp-K-min", type=float, default=None)
    p.add_argument("--contrast", type=float, default=0.15,
                   help="min |slope step| / sum|slopes| to accept a kink")
    p.add_argument("--min-plateau-ps", type=float, default=0.3,
                   help="rates with shorter per-T holds are flagged under-equilibrated")
    p.add_argument("--use", default="density", choices=["density", "energy"],
                   help="observable to headline the fit (density has the cleaner kink here)")
    args = p.parse_args()

    data = json.loads(Path(args.ladder).read_text(encoding="utf-8"))
    rundir = Path(args.ladder).parent
    name = data.get("name", "system")
    t_lo, t_hi = float(data["t_end_K"]), float(data["t_start_K"])
    dT = float(data["dT"])
    rates = list(data["rates_K_per_ps"])
    tg_exp = args.tg_exp if args.tg_exp is not None else data.get("tg_exp_K", 270.0)
    if args.rate_exp_K_min is not None:
        rate_exp = rate_K_per_ps_from_K_per_min(args.rate_exp_K_min)
        rate_exp_K_min = args.rate_exp_K_min
    else:
        rate_exp = data["rate_exp_K_per_ps"]
        rate_exp_K_min = data.get("rate_exp_K_min", 10.0)

    bounds = (t_lo, t_hi)
    rows = []
    for q in rates:
        tag = f"r{q:g}".replace(".", "p")
        csv_path = rundir / f"{name}_quench_{tag}.csv"
        if not csv_path.exists():
            print(f"  (skip {tag}: {csv_path.name} not found -- rate not finished?)")
            continue
        T, rho, epa = _read_curve(csv_path)
        tg_e, _, _ = estimate_tg(T, epa, t_bounds=bounds, min_slope_contrast=args.contrast)
        tg_d, _, _ = estimate_tg(T, rho, t_bounds=bounds, min_slope_contrast=args.contrast)
        plateau_ps = dT / q
        reliable = plateau_ps >= args.min_plateau_ps
        rows.append({"rate_K_per_ps": q, "tag": tag, "plateau_ps": plateau_ps,
                     "tg_energy_K": tg_e, "tg_density_K": tg_d,
                     "under_equilibrated": not reliable})

    # ---- table ----
    print(f"\n=== {name}: Tg re-extracted (bounds {bounds} K, contrast>={args.contrast}) ===")
    print(f"{'rate':>6} {'hold/ps':>8} {'Tg_E':>6} {'Tg_rho':>7}  flag")
    for r in rows:
        flag = "UNDER-EQUIL" if r["under_equilibrated"] else "ok"
        te = "  -  " if r["tg_energy_K"] is None else f"{r['tg_energy_K']:5.0f}"
        td = "  -  " if r["tg_density_K"] is None else f"{r['tg_density_K']:5.0f}"
        print(f"{r['rate_K_per_ps']:>6g} {r['plateau_ps']:>8.3f} {te:>6} {td:>7}  {flag}")

    key = "tg_energy_K" if args.use == "energy" else "tg_density_K"
    rel = [r for r in rows if (not r["under_equilibrated"]) and r[key] is not None]
    rr = [r["rate_K_per_ps"] for r in rel]
    tt = [r[key] for r in rel]
    print(f"\nFitting on {len(rel)} reliable {args.use} points: rates {rr}")

    ana_use = analyze_tg_rate(rr, tt, rate_exp, tg_exp) if len(rr) >= 2 else None
    if ana_use:
        lf = ana_use["linear_fit"]
        print(f"  slope = {lf['slope_K_per_decade']:.1f} K/decade (R^2={lf['r2']:.3f})  [robust]")
        if ana_use["tg_extrap_vft_K"] is not None:
            print(f"  VFT extrapolation -> {ana_use['tg_extrap_vft_K']:.0f} K "
                  f"(T0={ana_use['vft_fit']['T0_K']:.0f} K; resid {ana_use['resid_vft_K']:+.0f} K vs {tg_exp:.0f})")
        else:
            print("  VFT unavailable (need >=3 reliable points); linear extrapolation only:")
        print(f"  linear extrapolation -> {ana_use['tg_extrap_linear_K']:.0f} K "
              f"[illustrative; unphysical over ~14 decades]")
    else:
        print("  Not enough reliable points to fit yet (need >=2). Re-run when more rates finish.")

    # analyses for BOTH observables (reliable subsets) so the plot shows both fits
    def _fit(k):
        sub = [r for r in rows if (not r["under_equilibrated"]) and r[k] is not None]
        rs, ts = [r["rate_K_per_ps"] for r in sub], [r[k] for r in sub]
        return analyze_tg_rate(rs, ts, rate_exp, tg_exp) if len(rs) >= 2 else None

    ana_e, ana_d = _fit("tg_energy_K"), _fit("tg_density_K")

    out = {"phase": "3d", "name": name, "source_ladder": str(args.ladder),
           "tg_exp_K": tg_exp, "rate_exp_K_min": rate_exp_K_min, "rate_exp_K_per_ps": rate_exp,
           "contrast": args.contrast, "min_plateau_ps": args.min_plateau_ps, "headline_observable": args.use,
           "per_rate": rows, "analysis_energy": ana_e, "analysis_density": ana_d}
    save_run_config(rundir / f"{name}_tg_extrapolation.json", out)

    try:
        fig_path = plot_tg_vs_rate(
            [r["rate_K_per_ps"] for r in rows],
            [r["tg_energy_K"] for r in rows],
            [r["tg_density_K"] for r in rows],
            ana_e, ana_d, rate_exp, tg_exp,
            out_path=Path("figures/phase3") / f"phase3d_{name}_tg_vs_rate.png",
            title=f"{name}: Tg vs rate (reliable fit, {args.use}-> {rate_exp_K_min:g} K/min)",
        )
        print(f"\nPlot -> {fig_path}")
    except Exception as ex:  # noqa: BLE001
        print(f"  (plot skipped: {ex})")
    print(f"Saved -> {rundir}/{name}_tg_extrapolation.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
