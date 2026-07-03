"""Phase 2.5 - rigorous NPT density check with the MTK Nose-Hoover-chain barostat.

Phase 2 used the Berendsen barostat (not a rigorous ensemble) and found the 300 K
density coming out ~1% denser than the 0 K minimum - the opposite of thermal
expansion. This re-runs the SAME system (paracetamol form I supercell, float32,
isotropic cell) with the rigorous Martyna-Tobias-Klein Nose-Hoover-chain barostat
(``ase.md.nose_hoover_chain.IsotropicMTKNPT``). Same protocol; only the barostat
algorithm changes -> it isolates "Berendsen artifact" vs "MACE model property".

The ``run_npt_mtk`` driver this exercises is also exactly the barostat Phase 3
(amorphous glass) will use.

    python scripts/phase2p5_npt_mtk.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mdtools.crystal import crystal_report, density_g_cm3, load_cif, make_supercell_min_length  # noqa: E402
from mdtools.environment import print_gpu_report  # noqa: E402
from mdtools.io_utils import save_run_config  # noqa: E402
from mdtools.md import initialize_velocities, run_npt_mtk, run_nvt  # noqa: E402
from mdtools.potentials import make_mace_off_calc  # noqa: E402
from mdtools.seeds import set_global_seed  # noqa: E402

DEFAULT_CIF = "structures/paracetamol_form1_COD2007205.cif"
MACE_0K_DENSITY = 1.3225      # from the 0 K variable-cell relaxation (Phase 2)
EXPT_DENSITY_300K = 1.293     # literature paracetamol form I, room temperature


def mean_std(vals) -> tuple[float, float]:
    import numpy as np

    a = np.asarray(list(vals), float)
    return (float(a.mean()), float(a.std())) if a.size else (float("nan"), float("nan"))


def main() -> int:
    p = argparse.ArgumentParser(description="Phase 2.5 rigorous MTK-NPT density check")
    p.add_argument("--cif", default=DEFAULT_CIF)
    p.add_argument("--min-length", type=float, default=11.0)
    p.add_argument("--temperature", type=float, default=300.0)
    p.add_argument("--pressure", type=float, default=1.0)
    p.add_argument("--timestep", type=float, default=1.0)
    p.add_argument("--nvt-steps", type=int, default=1500)
    p.add_argument("--npt-steps", type=int, default=8000)
    p.add_argument("--loginterval", type=int, default=50)
    p.add_argument("--init-temp-factor", type=float, default=2.0)
    p.add_argument("--model", default="medium", choices=["small", "medium", "large"])
    p.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--outdir", default="runs/phase2p5")
    args = p.parse_args()

    from ase.io import write
    from ase.optimize import FIRE

    seed = set_global_seed(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    print_gpu_report()

    unit = load_cif(args.cif)
    cif_density = crystal_report(unit)["density_g_cm3"]
    atoms, reps = make_supercell_min_length(unit, args.min_length)
    print(f"\nsupercell {reps} -> {len(atoms)} atoms")
    atoms.calc = make_mace_off_calc(model=args.model, device="cuda", default_dtype=args.dtype)

    print("\n=== Pre-relax (FIRE, fixed cell) ===")
    FIRE(atoms, logfile=None).run(fmax=0.1, steps=100)
    initialize_velocities(atoms, temperature_K=args.init_temp_factor * args.temperature, seed=seed)

    print(f"\n=== NVT thermalize {args.nvt_steps} steps @ {args.temperature} K ===")
    run_nvt(atoms, temperature_K=args.temperature, timestep_fs=args.timestep,
            steps=args.nvt_steps, loginterval=args.loginterval)

    print(f"\n=== MTK NPT (rigorous) {args.npt_steps} steps @ {args.temperature} K / {args.pressure} bar ===")
    t0 = time.perf_counter()
    rec = run_npt_mtk(
        atoms,
        temperature_K=args.temperature,
        pressure_bar=args.pressure,
        timestep_fs=args.timestep,
        steps=args.npt_steps,
        trajectory=str(outdir / "mtk_npt.traj"),
        loginterval=args.loginterval,
    )
    wall = time.perf_counter() - t0
    write(outdir / "final.xyz", atoms)
    print(f"  done in {wall:.0f} s ({1000 * wall / args.npt_steps:.1f} ms/step)")

    keys = ["step", "time_ps", "T_K", "epot_eV", "ekin_eV", "volume_A3", "density_g_cm3", "pressure_bar"]
    with open(outdir / "phase2p5_series.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rec.rows:
            w.writerow({k: r.get(k, "") for k in keys})

    half = len(rec.rows) // 2
    T = mean_std([r["T_K"] for r in rec.rows[half:]])
    rho = mean_std([r["density_g_cm3"] for r in rec.rows[half:]])
    P = mean_std([r["pressure_bar"] for r in rec.rows[half:] if "pressure_bar" in r])
    final_rho = density_g_cm3(atoms)

    berendsen = None
    bpath = Path("runs/phase2/phase2_result.json")
    if bpath.exists():
        ms = json.loads(bpath.read_text()).get("npt_density_mean_std")
        berendsen = ms[0] if ms else None

    print("\n=== MTK NPT result (means over last half) ===")
    print(f"  T            : {T[0]:.1f} +/- {T[1]:.1f} K")
    print(f"  pressure     : {P[0]:.0f} +/- {P[1]:.0f} bar (target {args.pressure}; noisy)")
    print(f"  density      : {rho[0]:.4f} +/- {rho[1]:.4f} g/cm3 (final {final_rho:.4f})")

    print("\n=== Density comparison (g/cm3) ===")
    print(f"  0 K MACE minimum     : {MACE_0K_DENSITY:.4f}")
    print(f"  expt 150 K (CIF)     : {cif_density:.4f}")
    print(f"  expt ~300 K (lit.)   : {EXPT_DENSITY_300K:.4f}")
    if berendsen is not None:
        print(f"  Berendsen NPT 300 K  : {berendsen:.4f}  (non-rigorous)")
    print(f"  MTK NPT 300 K        : {rho[0]:.4f}  <-- rigorous")

    expands = rho[0] < MACE_0K_DENSITY
    if expands:
        verdict = ("MTK shows thermal EXPANSION (rho < 0 K minimum): the Phase-2 "
                   "densification was largely a Berendsen artifact.")
    else:
        verdict = ("MTK STILL densifies vs the 0 K minimum: the anomalous thermal "
                   "densification is a MACE model property, not a barostat artifact.")
    print(f"\nVERDICT: {verdict}")

    result = {
        "phase": 2.5,
        "barostat": "IsotropicMTKNPT",
        "seed": seed, "model": args.model, "dtype": args.dtype,
        "temperature_K": args.temperature, "pressure_bar": args.pressure,
        "nvt_steps": args.nvt_steps, "npt_steps": args.npt_steps,
        "n_atoms": len(atoms), "supercell_reps": list(reps),
        "T_mean_std": T, "pressure_mean_std": P,
        "density_mean_std": rho, "final_density_g_cm3": final_rho,
        "mace_0K_density": MACE_0K_DENSITY, "cif_density_150K": cif_density,
        "expt_density_300K": EXPT_DENSITY_300K, "berendsen_density_300K": berendsen,
        "ms_per_step": 1000 * wall / args.npt_steps,
        "expands_vs_0K": bool(expands), "verdict": verdict,
    }
    save_run_config(outdir / "phase2p5_result.json", result)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ts = [r["time_ps"] for r in rec.rows]
        ds = [r["density_g_cm3"] for r in rec.rows]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(ts, ds, lw=0.9, label="MTK NPT (rigorous)")
        ax.axhline(MACE_0K_DENSITY, ls="--", c="g", lw=0.8, label="0 K MACE min")
        ax.axhline(EXPT_DENSITY_300K, ls="--", c="b", lw=0.8, label="expt 300 K")
        if berendsen is not None:
            ax.axhline(berendsen, ls=":", c="r", lw=0.8, label="Berendsen 300 K")
        ax.set_xlabel("time (ps)")
        ax.set_ylabel("density (g/cm3)")
        ax.set_title("Phase 2.5: paracetamol form I - rigorous MTK NPT @ 300 K")
        ax.legend(loc="best", fontsize=8)
        figdir = Path("figures/phase2")
        figdir.mkdir(exist_ok=True)
        figpath = figdir / "phase2p5_mtk_density.png"
        fig.tight_layout()
        fig.savefig(figpath, dpi=120)
        print(f"\nPlot -> {figpath}")
    except Exception as ex:  # noqa: BLE001
        print(f"  (plot skipped: {ex})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
