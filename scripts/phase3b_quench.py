"""Phase 3b - melt-quench: cool the equilibrated sorbitol liquid into a glass.

Loads the equilibrated 500 K liquid (Phase 3a), cools it stepwise under NPT to a
low temperature, and records the equilibrium density and potential energy at each
temperature. The slope change in density-vs-T (and energy-vs-T) marks the glass
transition Tg, estimated as the intersection of liquid- and glass-branch lines.

    python scripts/phase3b_quench.py

NOTE on the quench rate: MD cools at ~K/ps, ~1e14x faster than experiment, so the
measured Tg is systematically ELEVATED. Treat absolute numbers with caution; the
method (and the rate-dependence) is the point.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mdtools.crystal import density_g_cm3  # noqa: E402
from mdtools.environment import print_gpu_report  # noqa: E402
from mdtools.io_utils import save_run_config  # noqa: E402
from mdtools.md import initialize_velocities, run_quench  # noqa: E402
from mdtools.potentials import make_mace_off_calc  # noqa: E402
from mdtools.seeds import set_global_seed  # noqa: E402
from mdtools.tg import estimate_tg  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Phase 3b melt-quench to a glass")
    p.add_argument("--in-xyz", default="runs/phase3/sorbitol_liquid_500K_equil.xyz")
    p.add_argument("--name", default="sorbitol")
    p.add_argument("--t-start", type=float, default=500.0)
    p.add_argument("--t-end", type=float, default=150.0)
    p.add_argument("--dT", type=float, default=10.0)
    p.add_argument("--rate", type=float, default=40.0, help="K/ps")
    p.add_argument("--pressure", type=float, default=1.0)
    p.add_argument("--timestep", type=float, default=0.5)
    p.add_argument("--model", default="medium", choices=["small", "medium", "large"])
    p.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--outdir", default="runs/phase3")
    args = p.parse_args()

    from ase.io import read, write

    seed = set_global_seed(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    print_gpu_report()

    atoms = read(args.in_xyz)
    atoms.pbc = True
    print(f"\nLoaded liquid: {len(atoms)} atoms, box {atoms.cell.lengths()[0]:.2f} A, "
          f"rho {density_g_cm3(atoms):.4f} g/cm3")
    atoms.calc = make_mace_off_calc(model=args.model, device="cuda", default_dtype=args.dtype)
    initialize_velocities(atoms, temperature_K=args.t_start, seed=seed)

    print(f"\n=== Quench {args.t_start} -> {args.t_end} K at {args.rate} K/ps "
          f"(dT={args.dT} K) ===")
    rows = run_quench(
        atoms,
        T_start=args.t_start, T_end=args.t_end, dT=args.dT, rate_K_per_ps=args.rate,
        pressure_bar=args.pressure, timestep_fs=args.timestep,
        trajectory=str(outdir / f"{args.name}_quench.traj"), loginterval=20,
    )
    write(outdir / f"{args.name}_glass_{int(args.t_end)}K.xyz", atoms)

    csv_path = outdir / f"{args.name}_quench.csv"
    keys = ["T_set", "T_K", "density_g_cm3", "epot_eV", "epot_per_atom"]
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in keys})

    temps = [r["T_set"] for r in rows]
    dens = [r["density_g_cm3"] for r in rows]
    epa = [r["epot_per_atom"] for r in rows]
    tg_rho, lo_r, hi_r = estimate_tg(temps, dens)
    tg_e, lo_e, hi_e = estimate_tg(temps, epa)

    print("\n=== Quench result ===")
    print(f"  liquid density (T={int(temps[0])}K): {dens[0]:.4f} g/cm3")
    print(f"  glass  density (T={int(temps[-1])}K): {dens[-1]:.4f} g/cm3")
    if tg_rho:
        print(f"  Tg from density-T : {tg_rho:.0f} K")
    if tg_e:
        print(f"  Tg from energy-T  : {tg_e:.0f} K")
    print(f"  (quench rate {args.rate} K/ps -> Tg is rate-elevated vs experiment)")

    result = {
        "phase": "3b", "name": args.name, "seed": seed,
        "model": args.model, "dtype": args.dtype,
        "t_start_K": args.t_start, "t_end_K": args.t_end, "dT": args.dT,
        "rate_K_per_ps": args.rate, "pressure_bar": args.pressure, "timestep_fs": args.timestep,
        "n_atoms": len(atoms),
        "liquid_density": dens[0], "glass_density": dens[-1],
        "tg_density_K": tg_rho, "tg_energy_K": tg_e,
        "glass_xyz": f"{args.name}_glass_{int(args.t_end)}K.xyz",
    }
    save_run_config(outdir / f"{args.name}_phase3b_result.json", result)

    try:
        import matplotlib
        import numpy as np

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
        Tg_txt = f"Tg~{tg_rho:.0f} K" if tg_rho else "Tg n/a"
        ax1.plot(temps, dens, "o-", ms=3, lw=0.8)
        if lo_r is not None:
            tt = np.array([min(temps), max(temps)])
            ax1.plot(tt, np.polyval(lo_r, tt), "--", c="g", lw=0.8)
            ax1.plot(tt, np.polyval(hi_r, tt), "--", c="r", lw=0.8)
            if tg_rho:
                ax1.axvline(tg_rho, ls=":", c="k", lw=0.8)
        ax1.set_xlabel("T (K)")
        ax1.set_ylabel("density (g/cm3)")
        ax1.set_title(f"{args.name}: density vs T  ({Tg_txt}, {args.rate:.0f} K/ps)")
        ax1.invert_xaxis()

        ax2.plot(temps, epa, "o-", ms=3, lw=0.8)
        if tg_e:
            ax2.axvline(tg_e, ls=":", c="k", lw=0.8)
        ax2.set_xlabel("T (K)")
        ax2.set_ylabel("potential energy (eV/atom)")
        ax2.set_title(f"{args.name}: energy vs T")
        ax2.invert_xaxis()

        figdir = Path("figures/phase3")
        figdir.mkdir(exist_ok=True)
        fig.tight_layout()
        fig.savefig(figdir / f"phase3b_{args.name}_quench_Tg.png", dpi=120)
        print(f"\nPlot -> figures/phase3/phase3b_{args.name}_quench_Tg.png")
    except Exception as ex:  # noqa: BLE001
        print(f"  (plot skipped: {ex})")

    print(f"Glass saved -> {outdir}/{args.name}_glass_{int(args.t_end)}K.xyz")
    print("Phase 3b OK - glass formed; ready for Phase 4 (RDF / structure).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
