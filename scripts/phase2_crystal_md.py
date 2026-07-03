"""Phase 2 - molecular crystal MD: NVT then NPT on paracetamol form I.

Loads a real paracetamol Form I crystal (monoclinic, COD 2007205), tiles it into
a supercell that satisfies the MACE-OFF cutoff, then:

  0. lightly pre-relaxes internal coordinates at fixed cell (FIRE) - X-ray H
     positions are systematically too short, and this avoids an initial blow-up,
  1. equilibrates at constant volume and 300 K (NVT, Langevin), and
  2. relaxes the cell at 300 K / 1 bar (NPT, Berendsen),

checking that the lattice stays stable (density near experiment, no collapse).

    python scripts/phase2_crystal_md.py                                # full run
    python scripts/phase2_crystal_md.py --nvt-steps 40 --npt-steps 40  # smoke test
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

# Make ``src/`` importable when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mdtools.crystal import (  # noqa: E402
    crystal_report,
    density_g_cm3,
    load_cif,
    make_supercell_min_length,
)
from mdtools.environment import print_gpu_report  # noqa: E402
from mdtools.io_utils import save_run_config  # noqa: E402
from mdtools.md import initialize_velocities, run_npt_berendsen, run_nvt  # noqa: E402
from mdtools.potentials import make_mace_off_calc  # noqa: E402
from mdtools.seeds import set_global_seed  # noqa: E402

DEFAULT_CIF = "structures/paracetamol_form1_COD2007205.cif"


def mean_std(values) -> tuple[float, float]:
    import numpy as np

    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(arr.std())


def tail_stat(rows, key, frac: float = 0.5) -> tuple[float, float]:
    """Mean/std of ``key`` over the last ``frac`` of ``rows``."""
    vals = [r[key] for r in rows if key in r]
    if not vals:
        return float("nan"), float("nan")
    n = max(1, int(len(vals) * frac))
    return mean_std(vals[-n:])


def main() -> int:
    p = argparse.ArgumentParser(description="Phase 2 crystal MD (NVT then NPT)")
    p.add_argument("--cif", default=DEFAULT_CIF)
    p.add_argument("--min-length", type=float, default=11.0, help="min cell vector (A) for supercell")
    p.add_argument("--temperature", type=float, default=300.0, help="K")
    p.add_argument("--pressure", type=float, default=1.0, help="bar")
    p.add_argument("--timestep", type=float, default=1.0, help="fs")
    p.add_argument("--nvt-steps", type=int, default=3000)
    p.add_argument("--npt-steps", type=int, default=5000)
    p.add_argument("--loginterval", type=int, default=50)
    p.add_argument("--init-temp-factor", type=float, default=2.0,
                   help="seed velocities at factor*T (equipartition headroom)")
    p.add_argument("--no-prerelax", dest="prerelax", action="store_false")
    p.add_argument("--prerelax-fmax", type=float, default=0.1)
    p.add_argument("--prerelax-steps", type=int, default=100)
    p.add_argument("--model", default="medium", choices=["small", "medium", "large"])
    p.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--outdir", default="runs/phase2")
    args = p.parse_args()

    from ase.io import write

    seed = set_global_seed(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    print_gpu_report()

    print(f"\n=== Loading crystal: {args.cif} ===")
    unit = load_cif(args.cif)
    rep = crystal_report(unit)
    print(f"  unit cell: {rep}")
    cif_density = rep["density_g_cm3"]

    atoms, reps = make_supercell_min_length(unit, min_length=args.min_length)
    print(
        f"  supercell {reps} -> {len(atoms)} atoms, "
        f"cell lengths {[round(x, 2) for x in atoms.cell.lengths()]} A"
    )

    print(f"\n=== MACE-OFF ({args.model}, cuda, {args.dtype}) ===")
    atoms.calc = make_mace_off_calc(model=args.model, device="cuda", default_dtype=args.dtype)

    e0 = float(atoms.get_potential_energy())
    f0 = atoms.get_forces()
    fmax0 = float((f0**2).sum(axis=1).max() ** 0.5)
    print(f"  single-point: E = {e0:.3f} eV ({e0 / len(atoms):.4f} eV/atom), max|F| = {fmax0:.3f} eV/A")

    if args.prerelax:
        from ase.optimize import FIRE

        print("\n=== Pre-relax internal coords (fixed cell, FIRE) ===")
        opt = FIRE(atoms, logfile=None)
        opt.run(fmax=args.prerelax_fmax, steps=args.prerelax_steps)
        f = atoms.get_forces()
        fm = float((f**2).sum(axis=1).max() ** 0.5)
        print(f"  after pre-relax: max|F| = {fm:.3f} eV/A in {opt.get_number_of_steps()} steps")

    # Seed velocities hot (factor * T): drawing Maxwell-Boltzmann velocities at T
    # and then letting energy equipartition into the lattice's potential modes
    # halves the instantaneous T, so starting hot settles near the target faster.
    initialize_velocities(
        atoms, temperature_K=args.init_temp_factor * args.temperature, seed=seed
    )
    dt = args.timestep

    print(f"\n=== NVT (Langevin) {args.nvt_steps} steps @ {args.temperature} K ===")
    t0 = time.perf_counter()
    nvt = run_nvt(
        atoms,
        temperature_K=args.temperature,
        timestep_fs=dt,
        steps=args.nvt_steps,
        trajectory=str(outdir / "nvt.traj"),
        loginterval=args.loginterval,
    )
    t_nvt = time.perf_counter() - t0
    nvt_ps = args.nvt_steps * dt / 1000.0
    print(f"  done in {t_nvt:.1f} s ({1000 * t_nvt / max(args.nvt_steps, 1):.1f} ms/step)")

    print(
        f"\n=== NPT (Berendsen) {args.npt_steps} steps @ "
        f"{args.temperature} K / {args.pressure} bar ==="
    )
    t0 = time.perf_counter()
    npt = run_npt_berendsen(
        atoms,
        temperature_K=args.temperature,
        pressure_bar=args.pressure,
        timestep_fs=dt,
        steps=args.npt_steps,
        trajectory=str(outdir / "npt.traj"),
        loginterval=args.loginterval,
    )
    t_npt = time.perf_counter() - t0
    print(f"  done in {t_npt:.1f} s ({1000 * t_npt / max(args.npt_steps, 1):.1f} ms/step)")

    write(outdir / "final.xyz", atoms)

    # Combined time series (offset NPT time by the NVT duration).
    series: list[dict] = [{"stage": "NVT", **r} for r in nvt.rows]
    for r in npt.rows:
        rr = dict(r)
        rr["time_ps"] = rr["time_ps"] + nvt_ps
        series.append({"stage": "NPT", **rr})

    csv_path = outdir / "phase2_series.csv"
    keys = ["stage", "step", "time_ps", "T_K", "epot_eV", "ekin_eV",
            "volume_A3", "density_g_cm3", "pressure_bar"]
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for row in series:
            w.writerow({k: row.get(k, "") for k in keys})

    nvt_T = tail_stat(nvt.rows, "T_K")
    npt_T = tail_stat(npt.rows, "T_K")
    npt_rho = tail_stat(npt.rows, "density_g_cm3")
    npt_P = tail_stat(npt.rows, "pressure_bar")
    final_density = density_g_cm3(atoms)
    drift = (final_density - cif_density) / cif_density * 100.0

    print("\n=== Stability analysis (means over last half of each stage) ===")
    print(f"  NVT  T            : {nvt_T[0]:.1f} +/- {nvt_T[1]:.1f} K   (target {args.temperature})")
    print(f"  NPT  T            : {npt_T[0]:.1f} +/- {npt_T[1]:.1f} K")
    print(f"  NPT  pressure     : {npt_P[0]:.0f} +/- {npt_P[1]:.0f} bar (target {args.pressure}; very noisy)")
    print(f"  CIF density (150K): {cif_density:.4f} g/cm3")
    print(f"  NPT density (300K): {npt_rho[0]:.4f} +/- {npt_rho[1]:.4f} g/cm3")
    print(f"  final density     : {final_density:.4f} g/cm3  ({drift:+.1f} % vs CIF)")

    stable = (0.80 < final_density / cif_density < 1.10) and abs(npt_T[0] - args.temperature) < 50.0

    result = {
        "phase": 2,
        "cif": args.cif,
        "seed": seed,
        "model": args.model,
        "dtype": args.dtype,
        "temperature_K": args.temperature,
        "pressure_bar": args.pressure,
        "init_temp_factor": args.init_temp_factor,
        "timestep_fs": dt,
        "nvt_steps": args.nvt_steps,
        "npt_steps": args.npt_steps,
        "supercell_reps": list(reps),
        "n_atoms": len(atoms),
        "unit_cell_report": rep,
        "single_point_eV": e0,
        "single_point_fmax": fmax0,
        "nvt_T_mean_std": nvt_T,
        "npt_T_mean_std": npt_T,
        "npt_pressure_mean_std": npt_P,
        "cif_density_g_cm3": cif_density,
        "npt_density_mean_std": npt_rho,
        "final_density_g_cm3": final_density,
        "density_change_pct": drift,
        "ms_per_step_nvt": 1000 * t_nvt / max(args.nvt_steps, 1),
        "ms_per_step_npt": 1000 * t_npt / max(args.npt_steps, 1),
        "stable": bool(stable),
    }
    save_run_config(outdir / "phase2_result.json", result)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ts = [r["time_ps"] for r in series]
        Ts = [r["T_K"] for r in series]
        ds = [r["density_g_cm3"] for r in series]
        fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
        ax1.plot(ts, Ts, lw=0.8)
        ax1.axhline(args.temperature, ls="--", c="k", lw=0.7)
        ax1.axvline(nvt_ps, ls=":", c="r")
        ax1.set_ylabel("T (K)")
        ax1.set_title("Phase 2: paracetamol form I  —  NVT | NPT (red = stage boundary)")
        ax2.plot(ts, ds, lw=0.8)
        ax2.axhline(cif_density, ls="--", c="k", lw=0.7, label="CIF (150 K)")
        ax2.axvline(nvt_ps, ls=":", c="r")
        ax2.set_ylabel("density (g/cm3)")
        ax2.set_xlabel("time (ps)")
        ax2.legend(loc="best", fontsize=8)
        figdir = Path("figures/phase2")
        figdir.mkdir(exist_ok=True)
        figpath = figdir / "phase2_paracetamol_TPV.png"
        fig.tight_layout()
        fig.savefig(figpath, dpi=120)
        print(f"\nPlot  -> {figpath}")
    except Exception as ex:  # noqa: BLE001
        print(f"  (plot skipped: {ex})")

    print(f"Series -> {csv_path}")
    print(f"\nPhase 2 {'OK - lattice stable' if stable else 'NEEDS REVIEW - check density/T'}.")
    return 0 if stable else 2


if __name__ == "__main__":
    raise SystemExit(main())
