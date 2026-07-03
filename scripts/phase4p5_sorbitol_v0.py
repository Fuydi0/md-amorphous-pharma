"""P4.5, refocused: measure MACE-OFF's over-densification on the ACTUAL Phase-5
chemistry -- crystalline Gamma-sorbitol -- not on paracetamol.

Rationale (the key reframing): the paracetamol permit showed B0 (the pressure
RESPONSE) is excellent but V0 is ~7% over-dense. B0/compressibility TRANSFERS
across chemistries; absolute V0 does NOT (paracetamol's aromatic/amide packing is
nothing like sorbitol's dense polyol H-bond network). So the number that actually
matters for Phase 5 is the V0 bias on SORBITOL. And because Phase 5 will be framed
in REDUCED strain relative to the potential's own V0 (never absolute volume), a
modest V0 bias is harmless -- this run just quantifies it and checks the relaxed
crystal is physically sane (no collapse).

Ground truth: Gamma-D-sorbitol, COD 2300046 (P2_1_2_1_2, Z=12, 312 atoms/cell,
V=2433.3 A^3, rho=1.492 g/cm^3 -- a room-temperature structure, so the 0 K MACE
volume is expected a few % smaller from thermal contraction ALONE; subtract ~2-4%
before attributing the rest to a MACE bias).

VRAM note: the c-axis is only 4.87 A, so minimum image at 5 A needs a 1x1x3
supercell (936 atoms). float64 would OOM the 16 GB card at that size; V0 (a minimum
LOCATION) is robust to float32 (unlike B0's shallow curvature), so float32 is used
and flagged.

Run:  python scripts/phase4p5_sorbitol_v0.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ase.filters import FrechetCellFilter  # noqa: E402
from ase.io import read  # noqa: E402
from ase.optimize import FIRE, LBFGS  # noqa: E402

CIF = ROOT / "structures/sorbitol_gamma_COD2300046.cif"
OUT = ROOT / "runs/phase4p5/sorbitol_v0.json"
RCUT = 5.0
FMAX = 3e-3          # V0 tolerance; looser than B0's 1e-3 (float32, minimum location)
STEPS = 2500
DTYPE = "float32"    # VRAM-safe at 936 atoms; adequate for V0 (not for B0)


def perp_widths(cell):
    cell = np.asarray(cell, float)
    V = abs(np.linalg.det(cell))
    return [V / np.linalg.norm(np.cross(cell[(i + 1) % 3], cell[(i + 2) % 3])) for i in range(3)]


def build_supercell():
    base = read(str(CIF))
    need = 2.0 * RCUT * 1.05
    for rep in [(1, 1, 2), (1, 1, 3), (1, 1, 4), (1, 2, 3), (2, 2, 3)]:
        sc = base.repeat(rep)
        w = perp_widths(sc.cell)
        if all(x > need for x in w):
            sc.pbc = True
            return base, sc, rep, w
    raise RuntimeError("no supercell satisfied minimum image")


def min_contact(atoms):
    d = atoms.get_all_distances(mic=True)
    return float(d[np.triu_indices(len(atoms), k=1)].min())


def main() -> int:
    base, sc, rep, widths = build_supercell()
    n_cells = int(np.prod(rep))
    V_ref_cell = base.get_volume()
    rho_ref = sum(base.get_masses()) * 1.66053906660 / V_ref_cell

    from mdtools.potentials import make_mace_off_calc
    sc.calc = make_mace_off_calc(model="medium", device="cuda", default_dtype=DTYPE)

    print(f"\nP4.5 sorbitol V0 -- Gamma-D-sorbitol COD 2300046\n" + "=" * 58)
    print(f"  supercell {rep} = {len(sc)} atoms; perp widths {[round(x,1) for x in widths]} (need >{2*RCUT*1.05:.1f})")
    print(f"  experimental (RT): V/cell {V_ref_cell:.1f} A^3, rho {rho_ref:.3f} g/cm^3")
    print(f"  relaxing at P=0 ({DTYPE}, fmax {FMAX})...", flush=True)

    ecf = FrechetCellFilter(sc, scalar_pressure=0.0)
    conv = bool(LBFGS(ecf, logfile=None).run(fmax=FMAX, steps=STEPS))
    n1 = 0
    if not conv:
        conv = bool(FIRE(ecf, logfile=None).run(fmax=FMAX, steps=STEPS))

    V0 = sc.get_volume()
    v0_cell = V0 / n_cells
    rho0 = sum(sc.get_masses()) * 1.66053906660 / V0
    dV = v0_cell / V_ref_cell - 1.0
    mc = min_contact(sc)
    fmax_final = float((sc.get_forces() ** 2).sum(axis=1).max() ** 0.5)

    print(f"\n  MACE V0/cell = {v0_cell:.1f} A^3  (rho {rho0:.3f})")
    print(f"  dV vs RT experiment = {100*dV:+.1f}%   [minus ~2-4% thermal (RT->0K) => MACE bias]")
    print(f"  converged={conv}  fmax_final={fmax_final:.1e}  min_contact={mc:.2f} A")
    print(f"\n  COMPARISON: paracetamol 5 A gave -7.2% (vs low-T). Sorbitol here: {100*dV:+.1f}% (vs RT).")
    if dV > -0.06:
        print("  => sorbitol over-densification is MILD once thermal is removed; the paracetamol")
        print("     -7% does NOT transfer. With Phase-5 framed in RELATIVE strain and B0 validated,")
        print("     the 5 A permit is USABLE for sorbitol. 6 A only needed for near-absolute density.")
    else:
        print("  => sorbitol V0 is ALSO strongly over-dense; the 6 A variant (2x2x2-equivalent)")
        print("     is warranted if near-absolute densities are needed. Relative-strain Phase 5 still OK.")

    res = {
        "system": "Gamma-D-sorbitol COD 2300046",
        "supercell": list(rep), "n_atoms": len(sc), "dtype": DTYPE,
        "perp_widths_A": [round(x, 2) for x in widths],
        "V_ref_per_cell_A3": V_ref_cell, "rho_ref_g_cm3": rho_ref,
        "V0_mace_per_cell_A3": v0_cell, "rho_mace_g_cm3": rho0,
        "dV_vs_RT_pct": 100 * dV,
        "converged": conv, "fmax_final_eV_A": fmax_final, "min_contact_A": mc,
        "note": ("dV is vs a ROOM-TEMPERATURE CIF; subtract ~2-4% thermal contraction to isolate "
                 "the MACE bias. B0 is validated on paracetamol (transfers); Phase 5 uses reduced "
                 "strain relative to this V0, so the absolute bias is harmless."),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(f"\n  report -> {OUT}\n" + "=" * 58)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
