"""Phase 3e - seed scatter: quantify the per-quench Tg noise directly.

Phase 3c/3d showed the ladder's Tg is noise-limited; comparing two independent
runs (Phase 3b 40 K/ps vs ladder 20 K/ps) hinted at ~100 K scatter. This script
MEASURES that noise: it runs the SAME quench at ONE fixed cooling rate several
times, changing only the random seed (i.e. the initial Maxwell-Boltzmann
velocities). MD is chaotic, so different velocities give independent trajectories
and independent glasses; the spread of the resulting Tg values is the real
per-quench uncertainty at this system size.

    python scripts/phase3e_seed_scatter.py --rate 20 --seeds 1000,1001,1002,1003,1004

Note on independence: we reseed velocities from the SAME equilibrated liquid
configuration. By the time the system cools through Tg (tens of ps) the
trajectories have fully decorrelated (Lyapunov time ~ps), so this is adequate;
for belt-and-braces independence one could also re-equilibrate positions per seed
(more expensive). Output = per-seed Tg (energy & density) + mean/std + a figure.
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
from mdtools.tg import estimate_tg  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Phase 3e per-seed Tg scatter at a fixed rate")
    p.add_argument("--in-xyz", default="runs/phase3/sorbitol_liquid_500K_equil.xyz")
    p.add_argument("--name", default="sorbitol")
    p.add_argument("--rate", type=float, default=20.0, help="single cooling rate, K/ps")
    p.add_argument("--seeds", default="1000,1001,1002,1003,1004",
                   help="comma-separated RNG seeds (one quench each)")
    p.add_argument("--t-start", type=float, default=500.0)
    p.add_argument("--t-end", type=float, default=150.0)
    p.add_argument("--dT", type=float, default=10.0)
    p.add_argument("--pressure", type=float, default=1.0)
    p.add_argument("--timestep", type=float, default=0.5)
    p.add_argument("--model", default="medium", choices=["small", "medium", "large"])
    p.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    p.add_argument("--contrast", type=float, default=0.10)
    p.add_argument("--outdir", default="runs/phase3e")
    args = p.parse_args()

    import numpy as np
    from ase.io import read, write

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    print_gpu_report()
    print(f"\nSeed-scatter at {args.rate:g} K/ps, {len(seeds)} seeds: {seeds}")

    calc = make_mace_off_calc(model=args.model, device="cuda", default_dtype=args.dtype)
    bounds = (args.t_end, args.t_start)
    keys = ["T_set", "T_K", "density_g_cm3", "epot_eV", "epot_per_atom"]
    rows = []

    for sd in seeds:
        set_global_seed(sd)
        atoms = read(args.in_xyz)
        atoms.pbc = True
        atoms.calc = calc
        initialize_velocities(atoms, temperature_K=args.t_start, seed=sd)
        t0 = time.perf_counter()
        curve = run_quench(
            atoms, T_start=args.t_start, T_end=args.t_end, dT=args.dT,
            rate_K_per_ps=args.rate, pressure_bar=args.pressure, timestep_fs=args.timestep,
            trajectory=str(outdir / f"{args.name}_seed{sd}.traj"), loginterval=20,
        )
        wall = time.perf_counter() - t0
        T = [r["T_set"] for r in curve]
        rho = [r["density_g_cm3"] for r in curve]
        epa = [r["epot_per_atom"] for r in curve]
        tg_e, _, _ = estimate_tg(T, epa, t_bounds=bounds, min_slope_contrast=args.contrast)
        tg_r, _, _ = estimate_tg(T, rho, t_bounds=bounds, min_slope_contrast=args.contrast)
        with open(outdir / f"{args.name}_seed{sd}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in curve:
                w.writerow({k: r[k] for k in keys})
        write(outdir / f"{args.name}_glass_seed{sd}.xyz", atoms)
        rows.append({"seed": sd, "tg_energy_K": tg_e, "tg_density_K": tg_r,
                     "glass_density": rho[-1], "wall_s": wall})
        print(f"  seed {sd}: Tg_E={None if tg_e is None else round(tg_e)}  "
              f"Tg_rho={None if tg_r is None else round(tg_r)}  "
              f"glass_rho={rho[-1]:.4f}  ({wall:.0f} s)")

    def stats(key):
        vals = [r[key] for r in rows if r[key] is not None]
        if len(vals) < 2:
            return None
        a = np.asarray(vals, float)
        return {"n": len(vals), "mean": float(a.mean()), "std": float(a.std(ddof=1)),
                "min": float(a.min()), "max": float(a.max()), "range": float(a.max() - a.min())}

    st_e, st_r = stats("tg_energy_K"), stats("tg_density_K")
    print("\n=== Tg scatter across seeds (the per-quench noise) ===")
    if st_e:
        print(f"  ENERGY : mean {st_e['mean']:.0f} +/- {st_e['std']:.0f} K "
              f"(n={st_e['n']}, range {st_e['min']:.0f}-{st_e['max']:.0f} = {st_e['range']:.0f} K spread)")
    if st_r:
        print(f"  DENSITY: mean {st_r['mean']:.0f} +/- {st_r['std']:.0f} K "
              f"(n={st_r['n']}, range {st_r['min']:.0f}-{st_r['max']:.0f} = {st_r['range']:.0f} K spread)")

    result = {"phase": "3e", "name": args.name, "rate_K_per_ps": args.rate,
              "seeds": seeds, "t_start_K": args.t_start, "t_end_K": args.t_end,
              "dT": args.dT, "timestep_fs": args.timestep, "model": args.model,
              "dtype": args.dtype, "per_seed": rows,
              "tg_energy_stats": st_e, "tg_density_stats": st_r}
    save_run_config(outdir / f"{args.name}_seed_scatter.json", result)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.5, 5))
        xe = [r["seed"] for r in rows if r["tg_energy_K"] is not None]
        ye = [r["tg_energy_K"] for r in rows if r["tg_energy_K"] is not None]
        xr = [r["seed"] for r in rows if r["tg_density_K"] is not None]
        yr = [r["tg_density_K"] for r in rows if r["tg_density_K"] is not None]
        ax.scatter(range(len(ye)), ye, s=70, color="#1f77b4", label="energy-Tg", zorder=5)
        ax.scatter(range(len(yr)), yr, s=70, facecolors="none", edgecolors="#ff7f0e",
                   label="density-Tg", zorder=5)
        if st_e:
            ax.axhspan(st_e["mean"] - st_e["std"], st_e["mean"] + st_e["std"],
                       color="#1f77b4", alpha=0.12)
            ax.axhline(st_e["mean"], color="#1f77b4", lw=1.0, ls="--")
        ax.set_xlabel("independent quench (seed index)")
        ax.set_ylabel("Tg (K)")
        ax.set_title(f"{args.name}: Tg scatter over {len(seeds)} seeds @ {args.rate:g} K/ps")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)
        figdir = Path("figures/phase3")
        figdir.mkdir(exist_ok=True)
        fig.tight_layout()
        fig.savefig(figdir / f"phase3e_{args.name}_seed_scatter.png", dpi=130)
        plt.close(fig)
        print(f"\nPlot -> figures/phase3/phase3e_{args.name}_seed_scatter.png")
    except Exception as ex:  # noqa: BLE001
        print(f"  (plot skipped: {ex})")

    print(f"Saved -> {outdir}/{args.name}_seed_scatter.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
