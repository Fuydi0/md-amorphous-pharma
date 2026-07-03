"""Phase 1 - single molecule geometry optimization with MACE-OFF.

Build a pharma molecule from SMILES (default: paracetamol), relax its geometry
to a local energy minimum with MACE-OFF, and sanity-check the result by
comparing key bond lengths to known reference values.

    python scripts/phase1_geometry_opt.py

Uses float64 by default (MACE recommends it for geometry optimization).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Make ``src/`` importable when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mdtools.build import molecule_from_smiles  # noqa: E402
from mdtools.environment import print_gpu_report  # noqa: E402
from mdtools.geometry import measure_bonds, rmsd_com_removed  # noqa: E402
from mdtools.io_utils import save_run_config  # noqa: E402
from mdtools.optimize import relax  # noqa: E402
from mdtools.potentials import make_mace_off_calc  # noqa: E402
from mdtools.seeds import set_global_seed  # noqa: E402

PARACETAMOL_SMILES = "CC(=O)Nc1ccc(O)cc1"

# (label, SMARTS, (idx_a, idx_b within the match), reference length / Angstrom).
# References are typical experimental / gas-phase values for these motifs; an
# isolated molecule relaxed by MACE will differ slightly from crystal values
# (no intermolecular H-bonding here).
PARACETAMOL_BONDS = [
    ("Carbonyl  C=O", "[CX3]=[OX1]", (0, 1), 1.23),
    ("Amide     C-N", "[CX3](=[OX1])[NX3]", (0, 2), 1.36),
    ("Amide N - ring C", "[NX3][c]", (0, 1), 1.41),
    ("Phenol    C-O", "[c][OX2H]", (0, 1), 1.37),
    ("Acetyl    C-C", "[CH3][CX3]=[OX1]", (0, 1), 1.50),
    ("Aromatic  C:C", "[c]:[c]", (0, 1), 1.39),
]


def main() -> int:
    p = argparse.ArgumentParser(description="Phase 1 geometry optimization")
    p.add_argument("--smiles", default=PARACETAMOL_SMILES)
    p.add_argument("--name", default="paracetamol")
    p.add_argument("--model", default="medium", choices=["small", "medium", "large"])
    p.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    p.add_argument("--fmax", type=float, default=0.01, help="eV/Angstrom")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--outdir", default="runs/phase1")
    args = p.parse_args()

    from ase.io import write

    seed = set_global_seed(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    print_gpu_report()

    print(f"\n=== Building {args.name} from SMILES: {args.smiles} ===")
    atoms, mol = molecule_from_smiles(args.smiles, seed=seed)
    print(f"  {len(atoms)} atoms, formula {atoms.get_chemical_formula()}")
    initial = atoms.copy()
    write(outdir / f"{args.name}_initial.xyz", atoms)

    print(f"\n=== Loading MACE-OFF ({args.model}, cuda, {args.dtype}) ===")
    atoms.calc = make_mace_off_calc(model=args.model, device="cuda", default_dtype=args.dtype)

    print(f"\n=== Relaxing to fmax < {args.fmax} eV/A (BFGS) ===")
    t0 = time.perf_counter()
    summary = relax(
        atoms,
        fmax=args.fmax,
        steps=args.steps,
        trajectory=str(outdir / f"{args.name}_opt.traj"),
    )
    wall = time.perf_counter() - t0
    write(outdir / f"{args.name}_relaxed.xyz", atoms)

    print(f"\n  converged        : {summary['converged']}")
    print(f"  steps            : {summary['n_steps']}")
    print(f"  energy initial   : {summary['energy_initial_eV']:.4f} eV")
    print(f"  energy final     : {summary['energy_final_eV']:.4f} eV")
    print(f"  energy drop      : {summary['energy_drop_eV']:.4f} eV")
    print(f"  final max force  : {summary['fmax_final_eV_per_A']:.4f} eV/A")
    print(f"  wall time        : {wall:.1f} s")

    disp = rmsd_com_removed(initial, atoms)
    print(f"  RMSD vs MMFF seed: {disp:.4f} A (COM-removed, no rot. align)")

    print("\n=== Bond-length sanity check (relaxed vs reference) ===")
    print(f"  {'bond':18s} {'measured':>9s} {'ref':>7s} {'delta':>8s}")
    bonds = measure_bonds(atoms, mol, PARACETAMOL_BONDS)
    for b in bonds:
        if b["found"]:
            print(
                f"  {b['label']:18s} {b['distance_A']:9.3f} "
                f"{b['reference_A']:7.2f} {b['delta_A']:+8.3f}"
            )
        else:
            print(f"  {b['label']:18s}   (not matched)")

    result = {
        "phase": 1,
        "name": args.name,
        "smiles": args.smiles,
        "seed": seed,
        "model": args.model,
        "dtype": args.dtype,
        "n_atoms": len(atoms),
        "formula": atoms.get_chemical_formula(),
        "wall_seconds": round(wall, 2),
        "rmsd_vs_seed_A": round(disp, 4),
        **summary,
        "bonds": bonds,
    }
    out = save_run_config(outdir / f"{args.name}_phase1_result.json", result)
    print(f"\nSaved -> {out}")

    if not summary["converged"]:
        print("\n!! Did not converge within step limit — raise --steps or relax --fmax.")
        return 2
    print("\nPhase 1 OK — geometry relaxed and sanity-checked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
