"""Phase 4.5 -- the "pressure permit": validate MACE-OFF's pressure derivative
(bulk modulus B0) against paracetamol form I before any Phase-5 compression.

A 0 K cold-compression E-V / P-V curve of the paracetamol form I crystal, fit with
Birch-Murnaghan and Vinet, gated against the experimental B0. This build incorporates
the adversarial design review (design-p45-eos-permit workflow), whose NO-GO-as-written
verdict fixed several traps:

* NO external D3. MACE-OFF23 is trained on wB97M-D3(BJ) DFT -> dispersion is already
  in the model; adding D3 would DOUBLE-COUNT. The real risk is the 5 A short-range
  cutoff (it over-densifies liquid water ~20%, cured to ~2% at 6 A). If the 5 A gate
  fails, the failure branch is to switch to a 6 A MACE-OFF variant, NOT add D3.
* Supercell sized PER CUTOFF from the minimum-image rule width > 2*rcut, checked at
  the MOST COMPRESSED volume. 5 A -> 2x2x1 (320 atoms) is fine; 6 A needs 2x2x2
  (640 atoms) because the 2x2x1 c-axis is only 11.55 A (< 12 A) along the soft
  pi-stacking direction that dominates B0.
* V0 = MACE's OWN P=0 relaxed volume (not the CIF), float64 (float32 force noise
  corrupts the shallow curvature that IS the bulk modulus).
* ANISOTROPIC constant-volume shape relaxation at each V (FrechetCellFilter
  constant_volume=True == VASP ISIF=4), chain-relaxed to avoid metastable jumps.
* Signed-residual gate (not a single-point B0 match): a residual P_MACE - P_ref that
  crosses zero mid-window is the fingerprint of the dispersion-vs-softening
  cancellation and FAILS the gate. Fitted B0' is reported, not assumed.
* 0 K vs 300 K caveat: a cold-curve B0 should sit in the UPPER part of the ~10-12 GPa
  band; a B0 well below 11 is a red flag for PES softening even if technically in-band.

Reference (design workflow, confidence moderate): paracetamol form I B0 ~ 11.6 GPa
(3rd-order BM; honest band 10-12), B0' unconstrained (~5-9, default 7). Form I stays
P2_1/n metastably to ~4 GPa; the I->II transition and anisotropy distort an isotropic
EOS above ~2-3 GPa, so the sampling ceiling is kept conservative.

Run (repo root, `md` env):
    python scripts/phase4p5_eos_permit.py                 # 5 A medium, 2x2x1
    python scripts/phase4p5_eos_permit.py --model <path> --rcut 6.0   # 6 A failure-branch
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ase.filters import FrechetCellFilter  # noqa: E402
from ase.io import read  # noqa: E402
from ase.optimize import FIRE, LBFGS  # noqa: E402

from mdtools import eos  # noqa: E402

CIF = ROOT / "structures/paracetamol_form1_COD2007205.cif"
OUT_JSON = ROOT / "runs/phase4p5/eos_permit.json"
FIG = ROOT / "figures/phase4/phase4p5_eos_permit.png"

# pinned reference (design workflow) -- see module docstring
B0_REF_GPA = 11.6
B0_REF_BAND = (10.0, 12.0)      # honest reference band
PASS_BAND = (9.3, 13.9)         # +/-20%
CLEAN_BAND = (10.4, 12.8)       # +/-10%
B0P_REF = 7.0
V_CELL_REF_A3 = 759.1           # low-T CIF single-cell volume (same ~0 K as the sim)

FMAX = 1e-3
STEPS = 2500
# compression reaches ~2 GPa only near s~0.885 (BM3, B0=11.6,B0'=7); sample past it,
# denser on the compression side where Phase 5 lives.
STRAINS = [0.87, 0.885, 0.90, 0.92, 0.94, 0.96, 0.98, 1.00, 1.02, 1.04]
MIN_CONTACT_A = 0.85            # reject any interatomic contact below this (unphysical)


def build_supercell(rcut: float):
    """Repeat the CIF so every perpendicular width > 2*rcut at the MOST compressed
    volume in the ladder (minimum-image safety along all axes, incl. soft c)."""
    base = read(str(CIF))
    comp = min(STRAINS) ** (1.0 / 3.0)          # linear shrink at densest point
    need = 2.0 * rcut / comp * 1.02             # 2% margin
    for rep in [(1, 1, 1), (2, 2, 1), (2, 2, 2), (2, 2, 3), (3, 3, 2)]:
        sc = base.repeat(rep)
        cell = np.asarray(sc.cell)
        V = abs(np.linalg.det(cell))
        widths = [V / np.linalg.norm(np.cross(cell[(i + 1) % 3], cell[(i + 2) % 3])) for i in range(3)]
        if all(w > need for w in widths):
            sc.pbc = True
            n_cells = int(np.prod(rep))
            return sc, rep, n_cells, widths
    raise RuntimeError(f"no supercell up to 3x3x2 satisfies width > {need:.1f} A for rcut={rcut}")


def min_interatomic_A(atoms) -> float:
    d = atoms.get_all_distances(mic=True)
    iu = np.triu_indices(len(atoms), k=1)
    return float(d[iu].min())


def relax(atoms, fmax=FMAX, steps=STEPS, constant_volume=False, scalar_pressure=None):
    """Relax through a FrechetCellFilter: LBFGS (fast, ~5x cheaper -- cf. the e_IS
    calibration) then a FIRE polish for the stubborn last decade if LBFGS stalls
    (variable-cell tight convergence is what tripped the first run). Full tight
    convergence matters: residual deviatoric stress makes the stress-route B0
    disagree with the energy-route B0."""
    kw = {}
    if constant_volume:
        kw["constant_volume"] = True
    if scalar_pressure is not None:
        kw["scalar_pressure"] = scalar_pressure
    ecf = FrechetCellFilter(atoms, **kw)
    opt = LBFGS(ecf, logfile=None)
    converged = bool(opt.run(fmax=fmax, steps=steps))
    n = int(opt.get_number_of_steps())
    if not converged:
        opt2 = FIRE(ecf, logfile=None)
        converged = bool(opt2.run(fmax=fmax, steps=steps))
        n += int(opt2.get_number_of_steps())
    return converged, n


def measure(atoms) -> dict:
    """Record E, V, P (from stress), and monitor quantities after a relaxation."""
    e = float(atoms.get_potential_energy())
    V = float(atoms.get_volume())
    stress = atoms.get_stress(voigt=True)
    P = eos.pressure_from_stress_trace(stress)          # GPa
    fmax = float((atoms.get_forces() ** 2).sum(axis=1).max() ** 0.5)
    return {"E_eV": e, "V_A3": V, "P_GPa": P, "fmax_eV_A": fmax,
            "min_contact_A": min_interatomic_A(atoms)}


def run_eos(calc, rcut: float) -> dict:
    sc, rep, n_cells, widths = build_supercell(rcut)
    sc.calc = calc
    log = []

    # P=0 relaxation -> MACE's own V0
    conv0, ns0 = relax(sc, scalar_pressure=0.0)
    m0 = measure(sc)
    V0 = m0["V_A3"]
    v0_cell = V0 / n_cells
    log.append(f"P=0 relax: conv={conv0} steps={ns0} V0={V0:.1f} (per-cell {v0_cell:.1f}, "
               f"ref {V_CELL_REF_A3:.1f}, {100*(v0_cell/V_CELL_REF_A3-1):+.1f}%)")

    from ase import Atoms  # for deep copies of relaxed states

    def scaled_copy(template: Atoms, target_V: float) -> Atoms:
        a = template.copy()
        s = (target_V / a.get_volume()) ** (1.0 / 3.0)
        a.set_cell(a.cell * s, scale_atoms=True)
        a.calc = calc
        return a

    # chain-relax outward from V0 in both directions (compression + expansion branches)
    rows = []
    ref_state = sc.copy(); ref_state.calc = calc
    rows.append({"strain": 1.0, **measure(ref_state), "converged": conv0, "branch": "ref"})

    prev = ref_state
    for s in sorted([x for x in STRAINS if x < 1.0], reverse=True):   # 0.98 -> 0.87
        a = scaled_copy(prev, s * V0)
        conv, ns = relax(a, constant_volume=True)
        rows.append({"strain": s, **measure(a), "converged": conv, "branch": "compress"})
        prev = a
    prev = ref_state
    for s in sorted([x for x in STRAINS if x > 1.0]):                 # 1.02 -> 1.04
        a = scaled_copy(prev, s * V0)
        conv, ns = relax(a, constant_volume=True)
        rows.append({"strain": s, **measure(a), "converged": conv, "branch": "expand"})
        prev = a

    rows.sort(key=lambda r: r["V_A3"])
    V = np.array([r["V_A3"] for r in rows])
    E = np.array([r["E_eV"] for r in rows])
    P = np.array([r["P_GPa"] for r in rows])

    # fits
    bm = eos.fit_ev(V, E, "birchmurnaghan")
    vinet = eos.fit_ev(V, E, "vinet")

    # stress-route B0: fit BM P(V) with V0 fixed to the energy-fit V0
    from scipy.optimize import curve_fit
    V0e = bm["V0_A3"]
    def pfun(Vv, B0, B0p):
        return eos.birch_murnaghan_pressure(Vv, V0e, B0, B0p) * eos.EV_A3_TO_GPA
    try:
        popt, _ = curve_fit(pfun, V, P, p0=[B0_REF_GPA / eos.EV_A3_TO_GPA, 7.0], maxfev=100000)
        B0_stress = float(popt[0] * eos.EV_A3_TO_GPA)
    except Exception as exc:  # noqa: BLE001
        B0_stress = float("nan")
        log.append(f"stress-route P(V) fit failed: {exc}")

    # convexity (d2E/dV2 > 0) via successive slopes
    order = np.argsort(V)
    Vs, Es = V[order], E[order]
    dEdV = np.gradient(Es, Vs)
    d2 = np.gradient(dEdV, Vs)
    convex = bool(np.all(d2[1:-1] > 0))

    # signed-residual diagnostic vs reference BM(11.6, 7)
    sr = eos.signed_residual_diagnostic(V, P, V0e, B0_REF_GPA, B0P_REF)

    # monitors
    max_force = float(max(r["fmax_eV_A"] for r in rows))
    min_contact = float(min(r["min_contact_A"] for r in rows))
    all_converged = all(r["converged"] for r in rows)
    p_max = float(P.max())

    # ---- GATE ----
    b0 = bm["B0_GPa"]
    checks = {
        "B0_in_pass_band": PASS_BAND[0] <= b0 <= PASS_BAND[1],
        "BM_Vinet_agree_5pct": abs(bm["B0_GPa"] - vinet["B0_GPa"]) / bm["B0_GPa"] < 0.05,
        "energy_stress_B0_agree_5pct": (np.isfinite(B0_stress)
                                        and abs(b0 - B0_stress) / b0 < 0.05),
        "residual_no_zero_crossing": not sr["crosses_zero_interior"],
        "V0_within_5pct_of_ref": abs(v0_cell / V_CELL_REF_A3 - 1.0) < 0.05,
        "EV_convex": convex,
        "all_points_converged": all_converged,
        "min_contact_ok": min_contact >= MIN_CONTACT_A,
        "max_force_converged": max_force <= 5 * FMAX,
    }
    passed = all(checks.values())
    clean = passed and (CLEAN_BAND[0] <= b0 <= CLEAN_BAND[1])
    # 0K-vs-300K expectation: cold B0 should sit high in the band
    thermal_flag = b0 < 11.0

    quant_ceiling = p_max if passed else 0.0

    return {
        "model_rcut_A": rcut,
        "supercell_rep": list(rep), "n_atoms": len(sc), "n_cells": n_cells,
        "perp_widths_A": [round(w, 2) for w in widths],
        "V0_A3": V0, "V0_per_cell_A3": v0_cell,
        "fit_birch_murnaghan": bm,
        "fit_vinet": vinet,
        "B0_stress_route_GPa": B0_stress,
        "reference": {"B0_GPa": B0_REF_GPA, "band": B0_REF_BAND, "pass_band": PASS_BAND,
                      "clean_band": CLEAN_BAND, "B0p_ref": B0P_REF},
        "signed_residual": sr,
        "convex": convex,
        "monitors": {"max_force_eV_A": max_force, "min_contact_A": min_contact,
                     "all_converged": all_converged},
        "p_range_GPa": [float(P.min()), p_max],
        "checks": checks,
        "passed": passed, "clean_pass": clean,
        "thermal_softening_flag": thermal_flag,
        "quantitative_pressure_ceiling_GPa": quant_ceiling,
        "curve": rows,
        "log": log,
    }


def make_figure(res: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = sorted(res["curve"], key=lambda r: r["V_A3"])
    V = np.array([r["V_A3"] for r in rows]); E = np.array([r["E_eV"] for r in rows])
    P = np.array([r["P_GPa"] for r in rows])
    bm = res["fit_birch_murnaghan"]
    Vg = np.linspace(V.min(), V.max(), 200)
    Ebm = eos.birch_murnaghan_energy(Vg, bm["E0_eV"], bm["V0_A3"],
                                     bm["B0_GPa"] / eos.EV_A3_TO_GPA, bm["B0_prime"])
    Pref = eos.birch_murnaghan_pressure(Vg, bm["V0_A3"], B0_REF_GPA / eos.EV_A3_TO_GPA,
                                        B0P_REF) * eos.EV_A3_TO_GPA

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    ax[0].plot(V, E - bm["E0_eV"], "o", ms=5); ax[0].plot(Vg, Ebm - bm["E0_eV"], "-")
    ax[0].set_xlabel("V (A^3)"); ax[0].set_ylabel("E - E0 (eV)")
    ax[0].set_title(f"E(V): BM3 B0={bm['B0_GPa']:.1f} GPa, B0'={bm['B0_prime']:.1f}")
    ax[1].plot(V, P, "o", ms=5, label="MACE P(V)")
    ax[1].plot(Vg, Pref, "--", label=f"ref BM (B0={B0_REF_GPA})")
    ax[1].axhline(0, color="k", lw=0.6); ax[1].set_xlabel("V (A^3)"); ax[1].set_ylabel("P (GPa)")
    ax[1].set_title("P(V) vs reference"); ax[1].legend(fontsize=8)
    resid = np.array(res["signed_residual"]["residual_GPa"])
    ax[2].plot(V, resid, "o-"); ax[2].axhline(0, color="crimson", lw=0.8)
    ax[2].set_xlabel("V (A^3)"); ax[2].set_ylabel("P_MACE - P_ref (GPa)")
    cz = res["signed_residual"]["crosses_zero_interior"]
    ax[2].set_title(f"signed residual (zero-crossing={cz})")
    verdict = "CLEAN PASS" if res["clean_pass"] else ("PASS" if res["passed"] else "FAIL")
    fig.suptitle(f"P4.5 EoS permit -- paracetamol form I -- {verdict} "
                 f"(rcut {res['model_rcut_A']} A, {res['n_atoms']} atoms)", fontsize=12)
    fig.tight_layout()
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=130); plt.close(fig)
    return FIG


def main() -> int:
    ap = argparse.ArgumentParser(description="P4.5 EoS pressure permit")
    ap.add_argument("--model", default="medium", help="MACE-OFF size or a model file path")
    ap.add_argument("--rcut", type=float, default=5.0, help="model cutoff (A); sets supercell size")
    args = ap.parse_args()

    from mdtools.potentials import make_mace_off_calc
    if args.model in ("small", "medium", "large"):
        calc = make_mace_off_calc(model=args.model, device="cuda", default_dtype="float64")
    else:
        from mace.calculators import mace_off
        calc = mace_off(model=args.model, device="cuda", default_dtype="float64")

    print(f"\nP4.5 EoS pressure permit -- rcut {args.rcut} A\n" + "=" * 60)
    res = run_eos(calc, args.rcut)
    for line in res["log"]:
        print("  " + line)

    bm, vinet = res["fit_birch_murnaghan"], res["fit_vinet"]
    print(f"\n  B0 (BM3)   = {bm['B0_GPa']:.2f} GPa   B0' = {bm['B0_prime']:.2f}")
    print(f"  B0 (Vinet) = {vinet['B0_GPa']:.2f} GPa")
    print(f"  B0 (stress)= {res['B0_stress_route_GPa']:.2f} GPa")
    print(f"  reference  = {B0_REF_GPA} GPa (band {B0_REF_BAND}, pass {PASS_BAND})")
    print(f"  V0/cell    = {res['V0_per_cell_A3']:.1f} A^3 (ref {V_CELL_REF_A3})")
    print(f"  P range    = {res['p_range_GPa'][0]:.2f} .. {res['p_range_GPa'][1]:.2f} GPa")
    print(f"  signed residual: max {res['signed_residual']['max_abs_residual_GPa']:.2f} GPa, "
          f"zero-crossing={res['signed_residual']['crosses_zero_interior']}")
    print("\n  GATE CHECKS:")
    for k, v in res["checks"].items():
        print(f"    [{'PASS' if v else 'FAIL'}] {k}")
    verdict = "CLEAN PASS" if res["clean_pass"] else ("PASS" if res["passed"] else "FAIL")
    print(f"\n  VERDICT: {verdict}")
    if res["thermal_softening_flag"]:
        print("  ^ WARNING: B0 < 11 GPa; a 0 K cold curve should sit HIGH in the band -> "
              "possible PES softening (see failure branch: try 6 A cutoff variant).")
    print(f"  quantitative pressure ceiling handed to Phase 5: "
          f"{res['quantitative_pressure_ceiling_GPa']:.2f} GPa")

    fig = make_figure(res)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(f"\n  figure -> {fig}\n  report -> {OUT_JSON}\n" + "=" * 60)
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
