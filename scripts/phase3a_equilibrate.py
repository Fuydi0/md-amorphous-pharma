"""Continue equilibrating a liquid at fixed (T, P) until its density plateaus.

Phase 3a's first NPT left the sorbitol density still drifting upward (the dilute
Packmol start compacts slowly in a viscous polyol). This extends the NPT from the
last trajectory frame, reports whether the density has plateaued (drift of the
last two quarters < 1%), and saves the equilibrated liquid for the quench (3b).

    python scripts/phase3a_equilibrate.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mdtools.crystal import density_g_cm3  # noqa: E402
from mdtools.md import initialize_velocities, run_npt_berendsen  # noqa: E402
from mdtools.potentials import make_mace_off_calc  # noqa: E402
from mdtools.seeds import set_global_seed  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Extend liquid equilibration until density plateaus")
    p.add_argument("--in-traj", default="runs/phase3/sorbitol_melt_npt.traj")
    p.add_argument("--temperature", type=float, default=500.0)
    p.add_argument("--pressure", type=float, default=1.0)
    p.add_argument("--timestep", type=float, default=0.5)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--loginterval", type=int, default=50)
    p.add_argument("--out-xyz", default="runs/phase3/sorbitol_liquid_500K_equil.xyz")
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()

    import numpy as np
    from ase.io import read, write

    set_global_seed(args.seed)
    atoms = read(args.in_traj, index=-1)
    atoms.pbc = True
    print(f"loaded {len(atoms)} atoms, box {[round(x, 2) for x in atoms.cell.lengths()]} A, "
          f"rho {density_g_cm3(atoms):.4f} g/cm3")

    atoms.calc = make_mace_off_calc(model="medium", device="cuda", default_dtype="float32")
    initialize_velocities(atoms, temperature_K=args.temperature, seed=args.seed)

    rec = run_npt_berendsen(
        atoms, temperature_K=args.temperature, pressure_bar=args.pressure,
        timestep_fs=args.timestep, steps=args.steps, bulk_modulus_GPa=2.0,
        trajectory="runs/phase3/sorbitol_equil_npt.traj", loginterval=args.loginterval,
    )

    rho = [r["density_g_cm3"] for r in rec.rows]
    q = max(1, len(rho) // 4)
    quarters = [float(np.mean(rho[i * q:(i + 1) * q])) for i in range(4)]
    drift = abs(quarters[-1] - quarters[-2]) / quarters[-2] * 100.0
    print(f"density by quarter: {[round(x, 4) for x in quarters]} g/cm3")
    print(f"last-two-quarters drift: {drift:.2f}%  -> {'PLATEAUED' if drift < 1.0 else 'STILL DRIFTING'}")
    print(f"final density: {density_g_cm3(atoms):.4f} g/cm3")

    write(args.out_xyz, atoms)
    print(f"saved equilibrated liquid -> {args.out_xyz}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
