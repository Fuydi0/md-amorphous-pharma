"""Phase 0 — Setup & sanity check.

Confirms the full chain works end to end:

    PyTorch sees the GPU  ->  MACE-OFF loads on the GPU  ->  energy + forces
    are computed for an H2O molecule.

If this prints an energy (with CUDA available), the whole stack is wired up and
Phase 0 is done. Run from the repo root inside the ``md`` conda env:

    python scripts/phase0_sanity_check.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Make ``src/`` importable when running this file directly (no install needed).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mdtools.environment import print_gpu_report  # noqa: E402
from mdtools.io_utils import save_run_config  # noqa: E402
from mdtools.potentials import make_mace_off_calc  # noqa: E402
from mdtools.seeds import set_global_seed  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 0 MACE-OFF sanity check")
    parser.add_argument("--model", default="medium", choices=["small", "medium", "large"])
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    parser.add_argument("--molecule", default="H2O", help="any ASE g2 molecule name")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--outdir", default="runs/phase0")
    args = parser.parse_args()

    from ase import build

    seed = set_global_seed(args.seed)
    env = print_gpu_report()

    print(f"\n=== Loading MACE-OFF ({args.model}, {args.device}, {args.dtype}) ===")
    t0 = time.perf_counter()
    calc = make_mace_off_calc(model=args.model, device=args.device, default_dtype=args.dtype)
    load_s = time.perf_counter() - t0
    print(f"  model loaded in {load_s:.1f} s")

    atoms = build.molecule(args.molecule)
    atoms.calc = calc

    print(f"\n=== Energy/forces for {args.molecule} ({len(atoms)} atoms) ===")
    t0 = time.perf_counter()
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    infer_s = time.perf_counter() - t0
    fmax = float((forces**2).sum(axis=1).max() ** 0.5)

    print(f"  potential energy : {energy:.6f} eV")
    print(f"  max |force|      : {fmax:.4f} eV/Angstrom")
    print(f"  inference time   : {infer_s * 1000:.1f} ms")

    result = {
        "phase": 0,
        "seed": seed,
        "model": args.model,
        "device": args.device,
        "dtype": args.dtype,
        "molecule": args.molecule,
        "n_atoms": len(atoms),
        "energy_eV": float(energy),
        "max_force_eV_per_A": fmax,
        "load_seconds": round(load_s, 3),
        "inference_seconds": round(infer_s, 4),
        "environment": env,
    }
    out = save_run_config(Path(args.outdir) / "phase0_result.json", result)
    print(f"\nSaved result -> {out}")

    if args.device == "cuda" and not env.get("cuda_available"):
        print("\n!! Requested cuda but PyTorch reports no CUDA. Check driver / WSL2 passthrough.")
        return 2
    print("\nPhase 0 OK  -  the MACE-OFF stack is wired up.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
