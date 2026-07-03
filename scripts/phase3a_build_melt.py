"""Phase 3a - build and melt a sorbitol liquid (precursor to the glass).

Sorbitol (D-glucitol, C6H14O6) is a pharmaceutical polyol and a good glass
former. We pack N molecules at ~liquid density with Packmol, then melt and
equilibrate a liquid at high T (default 500 K, well above the ~370 K melt). The
equilibrated liquid is saved as the starting point for the melt-quench (3b).

    python scripts/phase3a_build_melt.py
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mdtools.amorphous import build_packmol_box  # noqa: E402
from mdtools.build import molecule_from_smiles  # noqa: E402
from mdtools.crystal import density_g_cm3  # noqa: E402
from mdtools.environment import print_gpu_report  # noqa: E402
from mdtools.io_utils import save_run_config  # noqa: E402
from mdtools.md import initialize_velocities, run_npt_berendsen, run_nvt  # noqa: E402
from mdtools.potentials import make_mace_off_calc  # noqa: E402
from mdtools.seeds import set_global_seed  # noqa: E402

SORBITOL_SMILES = "OCC(O)C(O)C(O)C(O)CO"


def mean_std(vals):
    import numpy as np

    a = np.asarray(list(vals), float)
    return (float(a.mean()), float(a.std())) if a.size else (float("nan"), float("nan"))


def main() -> int:
    p = argparse.ArgumentParser(description="Phase 3a build + melt a molecular liquid")
    p.add_argument("--smiles", default=SORBITOL_SMILES)
    p.add_argument("--name", default="sorbitol")
    p.add_argument("--n-molecules", type=int, default=16)
    p.add_argument("--init-density", type=float, default=1.15, help="g/cm3 used for packing")
    p.add_argument("--melt-temp", type=float, default=500.0, help="K")
    p.add_argument("--timestep", type=float, default=0.5, help="fs (polyol: many O-H/C-H)")
    p.add_argument("--nvt-steps", type=int, default=4000)
    p.add_argument("--npt-steps", type=int, default=10000)
    p.add_argument("--loginterval", type=int, default=50)
    p.add_argument("--model", default="medium", choices=["small", "medium", "large"])
    p.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--outdir", default="runs/phase3")
    args = p.parse_args()

    from ase.io import write
    from ase.optimize import FIRE

    seed = set_global_seed(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    print_gpu_report()

    print(f"\n=== Building one {args.name} molecule from SMILES ===")
    mol, _ = molecule_from_smiles(args.smiles, seed=seed)
    print(f"  {mol.get_chemical_formula()} ({len(mol)} atoms)")

    print(f"\n=== Packing {args.n_molecules} molecules (Packmol) @ {args.init_density} g/cm3 ===")
    atoms = build_packmol_box(
        mol, args.n_molecules, args.init_density, workdir=outdir / "packmol", seed=seed
    )
    L = float(atoms.cell.lengths()[0])
    print(f"  {atoms.get_chemical_formula()} ({len(atoms)} atoms), cubic box {L:.2f} A, "
          f"density {density_g_cm3(atoms):.3f} g/cm3")
    write(outdir / f"{args.name}_packed.xyz", atoms)

    print(f"\n=== MACE-OFF ({args.model}, cuda, {args.dtype}) ===")
    atoms.calc = make_mace_off_calc(model=args.model, device="cuda", default_dtype=args.dtype)

    print("\n=== Pre-relax packing clashes (FIRE, fixed cell) ===")
    opt = FIRE(atoms, logfile=None)
    opt.run(fmax=0.5, steps=300)
    f = atoms.get_forces()
    fmax = float((f**2).sum(axis=1).max() ** 0.5)
    print(f"  max|F| = {fmax:.3f} eV/A after {opt.get_number_of_steps()} steps")

    initialize_velocities(atoms, temperature_K=args.melt_temp, seed=seed)
    dt = args.timestep

    print(f"\n=== NVT melt {args.nvt_steps} steps @ {args.melt_temp} K (dt={dt} fs) ===")
    t0 = time.perf_counter()
    nvt = run_nvt(atoms, temperature_K=args.melt_temp, timestep_fs=dt, steps=args.nvt_steps,
                  trajectory=str(outdir / f"{args.name}_melt_nvt.traj"), loginterval=args.loginterval)
    t_nvt = time.perf_counter() - t0
    print(f"  done in {t_nvt:.0f} s ({1000 * t_nvt / max(args.nvt_steps,1):.1f} ms/step)")

    print(f"\n=== NPT (Berendsen) {args.npt_steps} steps @ {args.melt_temp} K / 1 bar ===")
    t0 = time.perf_counter()
    npt = run_npt_berendsen(atoms, temperature_K=args.melt_temp, pressure_bar=1.0, timestep_fs=dt,
                            steps=args.npt_steps, bulk_modulus_GPa=2.0,
                            trajectory=str(outdir / f"{args.name}_melt_npt.traj"),
                            loginterval=args.loginterval)
    t_npt = time.perf_counter() - t0
    print(f"  done in {t_npt:.0f} s ({1000 * t_npt / max(args.npt_steps,1):.1f} ms/step)")

    write(outdir / f"{args.name}_liquid_{int(args.melt_temp)}K.xyz", atoms)

    half = len(npt.rows) // 2
    T = mean_std([r["T_K"] for r in npt.rows[half:]])
    rho = mean_std([r["density_g_cm3"] for r in npt.rows[half:]])
    final_rho = density_g_cm3(atoms)

    series = [{"stage": "NVT", **r} for r in nvt.rows] + [{"stage": "NPT", **r} for r in npt.rows]
    keys = ["stage", "step", "time_ps", "T_K", "epot_eV", "ekin_eV", "volume_A3", "density_g_cm3", "pressure_bar"]
    with open(outdir / f"{args.name}_melt_series.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in series:
            w.writerow({k: r.get(k, "") for k in keys})

    print(f"\n=== Liquid @ {args.melt_temp} K (means over last half of NPT) ===")
    print(f"  T       : {T[0]:.1f} +/- {T[1]:.1f} K")
    print(f"  density : {rho[0]:.4f} +/- {rho[1]:.4f} g/cm3 (final {final_rho:.4f})")

    result = {
        "phase": "3a", "name": args.name, "smiles": args.smiles,
        "n_molecules": args.n_molecules, "n_atoms": len(atoms),
        "init_density_packing": args.init_density, "melt_temp_K": args.melt_temp,
        "timestep_fs": dt, "nvt_steps": args.nvt_steps, "npt_steps": args.npt_steps,
        "model": args.model, "dtype": args.dtype, "seed": seed,
        "liquid_T_mean_std": T, "liquid_density_mean_std": rho, "final_density_g_cm3": final_rho,
        "box_A": L, "ms_per_step_npt": 1000 * t_npt / max(args.npt_steps, 1),
        "liquid_xyz": f"{args.name}_liquid_{int(args.melt_temp)}K.xyz",
    }
    save_run_config(outdir / f"{args.name}_phase3a_result.json", result)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ts = [r["time_ps"] for r in npt.rows]
        fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
        ax1.plot(ts, [r["T_K"] for r in npt.rows], lw=0.8)
        ax1.axhline(args.melt_temp, ls="--", c="k", lw=0.7)
        ax1.set_ylabel("T (K)")
        ax1.set_title(f"Phase 3a: {args.name} liquid equilibration (NPT @ {args.melt_temp:.0f} K)")
        ax2.plot(ts, [r["density_g_cm3"] for r in npt.rows], lw=0.8)
        ax2.set_ylabel("density (g/cm3)")
        ax2.set_xlabel("time (ps)")
        figdir = Path("figures/phase3")
        figdir.mkdir(exist_ok=True)
        fig.tight_layout()
        fig.savefig(figdir / f"phase3a_{args.name}_melt.png", dpi=120)
        print(f"\nPlot -> figures/phase3/phase3a_{args.name}_melt.png")
    except Exception as ex:  # noqa: BLE001
        print(f"  (plot skipped: {ex})")

    print(f"\nLiquid saved -> {outdir}/{args.name}_liquid_{int(args.melt_temp)}K.xyz")
    print("Phase 3a OK - ready for the quench (Phase 3b).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
