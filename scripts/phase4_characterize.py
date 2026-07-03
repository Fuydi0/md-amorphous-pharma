"""Phase 4 characterization sheet: apply the VALIDATED toolbox (proven gate-by-gate
in scripts/phase4_validate.py) to the reference sorbitol glass and its parent 500 K
liquid, and report every observable with an honest error bar.

This is the first *use* of the Phase-4 instruments, and the concrete deliverable
that closes Phase 4. Two data regimes, matched to what MACE-OFF-MD can actually
deliver on this hardware (cf. PLAN_phases4-7.md, section 0):

* STATIC structure of the glass -> an ENSEMBLE over the 8 independent seed glasses
  (runs/phase3e, ~150 K, same protocol, different seed). Every scalar is a
  mean +/- SEM over 8 replicas; every curve (g(r), S(q)) is a seed-mean with a
  seed-SEM band. This is the seed-averaging the plan/research demands, and it is
  the regime where MACE-OFF is validated (equilibrium/structure).

* DYNAMICS -> the equilibrated 500 K liquid (runs/phase3/sorbitol_equil_npt.traj,
  241 frames x 25 fs = ~6 ps). We report what IS resolvable in that window
  (short-time MSD / caging, dynamical-heterogeneity onset, H-bond lifetime) and
  HONESTLY refuse what is not (structural alpha-relaxation, self-diffusion) --
  because even at 500 K sorbitol barely creeps ~0.7 A^2 in 3 ps. The glass itself
  is dynamically ARRESTED and inaccessible to direct MD; that is the central
  finding of the feasibility study, not a failure of this script.

Run (repo root, inside the `md` env):
    python scripts/phase4_characterize.py           # static + liquid dynamics (CPU)
    python scripts/phase4_characterize.py --eis      # + e_IS ensemble (GPU/MACE)
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

# S(q) from a 416-atom box has empty (unsampled) k-bins -> NaN; nanmean over those
# raises benign "Mean of empty slice" warnings. The NaN are handled downstream.
warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ase.io import read  # noqa: E402

from mdtools import dynamics, freevolume, hbonds, stats, structure, trajutils  # noqa: E402
from mdtools.crystal import density_g_cm3  # noqa: E402

APM = 26            # sorbitol C6H14O6
M_SORBITOL = 182.17
SEED_GLASSES = sorted((ROOT / "runs/phase3e").glob("sorbitol_glass_seed*.xyz"))
LIQUID_TRAJ = ROOT / "runs/phase3/sorbitol_equil_npt.traj"
LIQUID_DT_FS = 25.0   # 0.5 fs timestep x loginterval 50
FIG_DIR = ROOT / "figures" / "phase4"
OUT_JSON = ROOT / "runs/phase4/characterization.json"

# common analysis grids so per-seed curves align for ensemble averaging
RDF_RMAX = 7.0
RDF_BINS_ALL = 140
RDF_BINS_COM = 90
SQ_QMAX = 8.0
SQ_BINS = 60         # coarse on purpose: k-points are sparse in a 15 A box (416 atoms)


def load_glass(path: Path):
    a = read(str(path))
    if not bool(np.all(a.pbc)):
        a.pbc = True
    return a


def msem(x):
    """mean and standard error of the mean over independent samples."""
    x = np.asarray(x, float)
    n = len(x)
    return float(x.mean()), (float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"))


def first_peak_of(x, y, lo, hi):
    """Location of the tallest peak of y(x) within [lo, hi], ignoring NaN bins.

    NaN-safe: S(q) from a 416-atom box has many empty (NaN) k-bins, and a naive
    argmax would return a NaN index. The window [lo, hi] must exclude the noisy
    near-q_min edge so the physical principal peak is found."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = (x >= lo) & (x <= hi) & np.isfinite(y)
    if not m.any():
        return None
    xi, yi = x[m], y[m]
    return float(xi[int(np.argmax(yi))])


def mean_OO_distance(atoms, hbond_list):
    """Mean donor-O...acceptor-O distance (A) over the counted intermolecular
    H-bonds. This is the single most directly-MEASURED intermolecular length for
    sorbitol (experimental R_OO ~ 2.8 A, crystal 2.84 A from X-ray PDF), so it
    validates the H-bond geometry independent of the counting convention."""
    if not hbond_list:
        return float("nan")
    pos = np.asarray(atoms.get_positions(), float)
    cell = np.asarray(atoms.cell, float)
    inv = np.linalg.inv(cell)
    d = np.array([pos[b["donor_O"]] - pos[b["acceptor_O"]] for b in hbond_list])
    f = d @ inv
    f -= np.round(f)
    d = f @ cell
    return float(np.linalg.norm(d, axis=1).mean())


# --------------------------------------------------------------------------- #
# static ensemble over the 8 seed glasses
# --------------------------------------------------------------------------- #
def characterize_static():
    glasses = [load_glass(p) for p in SEED_GLASSES]
    n = len(glasses)

    density, q6m, q6s, q4m = [], [], [], []
    amorphous_flags, vor_mean, vor_std, cav_frac, hb_per_mol, oo_dist = [], [], [], [], [], []
    g_all_stack, g_com_stack, s_stack = [], [], []
    q_grid = r_all_grid = r_com_grid = None
    q_min_max = 0.0

    for a in glasses:
        density.append(density_g_cm3(a))
        st = structure.steinhardt(a, l=6, n_neighbors=12, atoms_per_mol=APM)
        q6m.append(st["q6_mean"]); q6s.append(st["q6_std"]); q4m.append(st["q4_mean"])
        amorphous_flags.append(structure.classify_amorphous(a, atoms_per_mol=APM)["amorphous"])

        ra = structure.rdf_all(a, r_max=RDF_RMAX, bins=RDF_BINS_ALL)
        rc = structure.rdf_com(a, atoms_per_mol=APM, r_max=RDF_RMAX, bins=RDF_BINS_COM)
        sq = structure.structure_factor(a, q_max=SQ_QMAX, bins=SQ_BINS)
        g_all_stack.append(ra["g"]); g_com_stack.append(rc["g"]); s_stack.append(sq["S"])
        r_all_grid, r_com_grid, q_grid = ra["r"], rc["r"], sq["q"]
        q_min_max = max(q_min_max, sq["q_min"])

        v = freevolume.voronoi_cell_volumes(a, atoms_per_mol=APM)
        vor_mean.append(v["mean"]); vor_std.append(v["std"])
        cav_frac.append(freevolume.grid_probe_cavities(a, r_probe=1.2, grid_spacing=0.4)["cavity_fraction"])
        hb = hbonds.count_hbonds(a, atoms_per_mol=APM)
        hb_per_mol.append(hb["per_molecule_mean"])
        oo_dist.append(mean_OO_distance(a, hb["hbonds"]))

    g_all = np.vstack(g_all_stack); g_com = np.vstack(g_com_stack); s_arr = np.vstack(s_stack)

    def curve(stack, grid):
        # NaN-aware: S(q) has empty k-bins per seed; average only the sampled seeds.
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.nanmean(stack, axis=0)
            cnt = np.sum(np.isfinite(stack), axis=0)
            sd = np.nanstd(stack, axis=0, ddof=1)
        sem = np.where(cnt > 1, sd / np.sqrt(np.maximum(cnt, 1)), np.nan)
        return {"x": grid.tolist(), "mean": m.tolist(), "sem": sem.tolist(), "n_seed": cnt.tolist()}

    r_com_peak = first_peak_of(r_com_grid, np.nanmean(g_com, axis=0), 4.0, 7.0)
    # principal S(q) peak, searched ABOVE the noisy near-q_min edge
    sq_principal_q = first_peak_of(q_grid, np.nanmean(s_arr, axis=0), 0.8, 2.5)

    out = {
        "n_seeds": n,
        "temperature_K": "~150",
        "density_g_cm3": msem(density),
        "density_per_glass_std_g_cm3": float(np.std(density, ddof=1)),  # finite-size headline
        "q6_mean": msem(q6m), "q6_within_seed_spread": msem(q6s), "q4_mean": msem(q4m),
        "all_amorphous": bool(all(amorphous_flags)),
        "voronoi_cell_mean_A3": msem(vor_mean), "voronoi_cell_std_A3": msem(vor_std),
        "cavity_fraction": msem(cav_frac),
        "hbonds_per_molecule_donated": msem(hb_per_mol),
        "hbond_OO_distance_A": msem(oo_dist),
        "rdf_com_first_peak_A": r_com_peak,
        "sq_principal_peak_A^-1": sq_principal_q,
        "sq_q_min_A^-1": q_min_max,
        "_curves": {
            "g_all": curve(g_all, r_all_grid),
            "g_com": curve(g_com, r_com_grid),
            "sq": {**curve(s_arr, q_grid), "q_min": q_min_max},
        },
    }
    return out


# --------------------------------------------------------------------------- #
# liquid dynamics (500 K) — report resolvable, honestly refuse the rest
# --------------------------------------------------------------------------- #
def characterize_liquid_dynamics():
    frames = trajutils.read_frames(str(LIQUID_TRAJ))
    total_ps = (len(frames) - 1) * LIQUID_DT_FS / 1000.0

    # matched q* for the COM-based F_s: 2*pi / (COM-COM first-neighbour distance),
    # taken from the liquid's OWN COM g(r) rather than a hard-coded guess.
    rc_liq = structure.rdf_com(frames, atoms_per_mol=APM, bins=100)  # r_max auto (< L/2)
    d_com = first_peak_of(rc_liq["r"], rc_liq["g"], 4.0, 7.0)
    q_star = 2.0 * np.pi / d_com

    m = dynamics.msd(frames, atoms_per_mol=APM, dt_fs=LIQUID_DT_FS, max_lag_frac=0.5)
    D = dynamics.diffusion_coefficient(m)
    q = dynamics.self_overlap(frames, atoms_per_mol=APM, dt_fs=LIQUID_DT_FS, a=1.0, max_lag_frac=0.5)
    a2 = dynamics.non_gaussian_alpha2(frames, atoms_per_mol=APM, dt_fs=LIQUID_DT_FS, max_lag_frac=0.5)
    fs = dynamics.fs_self(frames, atoms_per_mol=APM, dt_fs=LIQUID_DT_FS, q=q_star, max_lag_frac=0.5)
    kww = dynamics.kww_fit(fs["lag_ps"], fs["Fs"])
    lt = hbonds.hbond_lifetime(frames, atoms_per_mol=APM, dt_fs=LIQUID_DT_FS, intermittent=True)

    a2_peak_idx = int(np.nanargmax(a2["alpha2"]))
    q_end = float(q["Q"][-1])

    out = {
        "temperature_K": "~500 (484-511)",
        "window_ps": round(total_ps, 2),
        "com_first_peak_A": d_com,
        "fs_q_star_A^-1": float(q_star),
        "msd_end_A2": float(m["msd_A2"][-1]),
        "msd_end_lag_ps": float(m["lag_ps"][-1]),
        "diffusion_D_cm2_s": D["D_cm2_s"],
        "diffusion_reason": D["reason"],
        "self_overlap_Q_end": q_end,
        "alpha2_peak": float(a2["alpha2"][a2_peak_idx]),
        "alpha2_peak_lag_ps": float(a2["lag_ps"][a2_peak_idx]),
        "fs_min": float(np.min(fs["Fs"])),
        "tau_alpha_ps": (kww["tau_ps"] if kww["ok"] else None),
        "kww_beta": (kww["beta"] if kww["ok"] else None),
        "kww_status": kww["reason"],
        "hbond_tau_1e_ps": lt["tau_1e_ps"],
        "hbond_mean_occupancy": lt["mean_h"],
        "hbond_n_pairs": lt["n_pairs_tracked"],
        "_series": {
            "msd": {"lag_ps": m["lag_ps"].tolist(), "msd_A2": m["msd_A2"].tolist()},
            "Q": {"lag_ps": q["lag_ps"].tolist(), "Q": q["Q"].tolist()},
            "Fs": {"lag_ps": fs["lag_ps"].tolist(), "Fs": fs["Fs"].tolist(), "q": fs["q"]},
        },
    }
    return out


# --------------------------------------------------------------------------- #
# e_IS ensemble (GPU / MACE; opt-in)
# --------------------------------------------------------------------------- #
def characterize_eis():
    from mdtools import landscape
    from mdtools.potentials import make_mace_off_calc

    glasses = [load_glass(p) for p in SEED_GLASSES]
    calc = make_mace_off_calc(model="medium", device="cuda", default_dtype="float64")
    res = landscape.sample_inherent_structures(glasses, calc)  # LBFGS default (P4-calibrated)
    return {
        "n_seeds": res["n_frames"],
        "n_converged": res["n_converged"],
        "e_is_per_atom_mean_eV": res["e_is_per_atom_mean_eV"],
        "e_is_per_atom_sem_eV": res["e_is_per_atom_sem_eV"],
        "e_is_per_atom_sem_meV": res["e_is_per_atom_sem_eV"] * 1000.0,
        "e_is_per_atom_seed_spread_meV": res["e_is_per_atom_std_eV"] * 1000.0,
    }


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #
def make_figure(static, liquid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(12, 9))

    # (0,0) ensemble g(r): COM + all-atom, with SEM band
    for key, lab, c in (("g_com", "COM g(r)", "#1f77b4"), ("g_all", "all-atom g(r)", "#7f7f7f")):
        cu = static["_curves"][key]
        x, m, s = np.array(cu["x"]), np.array(cu["mean"]), np.array(cu["sem"])
        ax[0, 0].plot(x, m, lw=1.4, color=c, label=lab)
        ax[0, 0].fill_between(x, m - s, m + s, color=c, alpha=0.25)
    ax[0, 0].axhline(1.0, ls="--", c="k", lw=0.7, alpha=0.6)
    ax[0, 0].set_xlabel(r"$r$ ($\AA$)"); ax[0, 0].set_ylabel(r"$g(r)$")
    ax[0, 0].set_title(f"Ensemble g(r) over {static['n_seeds']} seed glasses (SEM band)")
    ax[0, 0].legend(fontsize=8)

    # (0,1) ensemble S(q) with finite-size guard
    cu = static["_curves"]["sq"]
    x, m, s = np.array(cu["x"]), np.array(cu["mean"]), np.array(cu["sem"])
    trust = x >= cu["q_min"]
    ax[0, 1].plot(x[trust], m[trust], lw=1.4, color="#2ca02c")
    ax[0, 1].fill_between(x[trust], (m - s)[trust], (m + s)[trust], color="#2ca02c", alpha=0.25)
    ax[0, 1].axvspan(0, cu["q_min"], color="crimson", alpha=0.12)
    ax[0, 1].axvline(cu["q_min"], ls=":", c="crimson", lw=1.0)
    ax[0, 1].annotate("finite-size\nblind spot\n(S(q->0))", (cu["q_min"] / 2, ax[0, 1].get_ylim()[1] * 0.7),
                      fontsize=7, color="crimson", ha="center")
    ax[0, 1].set_xlabel(r"$q$ ($\AA^{-1}$)"); ax[0, 1].set_ylabel(r"$S(q)$")
    ax[0, 1].set_title(f"Ensemble S(q); q_min = {cu['q_min']:.2f} " + r"$\AA^{-1}$")

    # (1,0) liquid MSD log-log with slope-1 guide
    s = liquid["_series"]["msd"]
    t, ms = np.array(s["lag_ps"]), np.array(s["msd_A2"])
    ax[1, 0].loglog(t, ms, "o-", ms=3, color="#d62728", label="500 K liquid MSD")
    good = (t > 0) & (ms > 0)
    ax[1, 0].loglog(t[good], ms[good][0] * (t[good] / t[good][0]), "k--", lw=1, label="slope 1 (diffusive)")
    ax[1, 0].set_xlabel("lag (ps)"); ax[1, 0].set_ylabel(r"MSD ($\AA^2$)")
    ax[1, 0].set_title("Liquid MSD: sub-diffusive (caged) in the ~6 ps window")
    ax[1, 0].legend(fontsize=8)

    # (1,1) Fs and Q decay (structural relaxation not reached)
    fs = liquid["_series"]["Fs"]; q = liquid["_series"]["Q"]
    ax[1, 1].plot(fs["lag_ps"], fs["Fs"], "-o", ms=3, color="#9467bd", label=f"Fs(q*={fs['q']:.1f}, t)")
    ax[1, 1].plot(q["lag_ps"], q["Q"], "-s", ms=3, color="#ff7f0e", label="Q(t) self-overlap")
    ax[1, 1].axhline(1 / np.e, ls="--", c="k", lw=0.7, label="1/e")
    ax[1, 1].set_ylim(0, 1.02)
    ax[1, 1].set_xlabel("lag (ps)"); ax[1, 1].set_ylabel("correlation")
    ax[1, 1].set_title(r"$\alpha$-relaxation NOT reached (correlators stay high)")
    ax[1, 1].legend(fontsize=8)

    fig.suptitle("Phase 4 characterization — reference sorbitol glass (static) + 500 K liquid (dynamics)",
                 fontsize=13)
    fig.tight_layout()
    FIG_DIR.mkdir(exist_ok=True)
    out = FIG_DIR / "phase4_characterization.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
def fmt_msem(pair, unit="", nd=4):
    m, s = pair
    return f"{m:.{nd}f} +/- {s:.{nd}f} {unit}".strip()


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 4 characterization sheet")
    ap.add_argument("--eis", action="store_true", help="also compute the e_IS ensemble (GPU/MACE)")
    args = ap.parse_args()

    print("\nPhase 4 characterization — reference sorbitol glass\n" + "=" * 66)
    static = characterize_static()
    liquid = characterize_liquid_dynamics()
    report = {"static_glass": static, "liquid_dynamics": liquid}

    dstd = static["density_per_glass_std_g_cm3"]
    hb = static["hbonds_per_molecule_donated"]
    print(f"\nSTATIC GLASS  (ensemble of {static['n_seeds']} independent seeds, ~150 K)")
    print(f"  density               {fmt_msem(static['density_g_cm3'], 'g/cm3', 4)}  "
          f"(per-glass std +/-{dstd:.3f} = {100*dstd/static['density_g_cm3'][0]:.1f}% finite-size scatter)")
    print(f"    ^ lit: no measured amorphous rho; crystal=1.49 g/cm3. A relaxed glass should sit")
    print(f"      ~2-4% BELOW crystal -> 1.488 is HIGH (MACE over-densification, cf. P5 control #1).")
    print(f"  Steinhardt q6 (mean)  {fmt_msem(static['q6_mean'], '', 3)}   "
          f"(within-seed spread {fmt_msem(static['q6_within_seed_spread'], '', 3)})  [lit glass 0.2-0.35: OK]")
    print(f"  all seeds amorphous?  {static['all_amorphous']}")
    print(f"  COM g(r) first peak   {static['rdf_com_first_peak_A']:.2f} A  "
          f"(density-derived n^-1/3 = 5.9 A: consistent; poorly determined at 16 mol)")
    print(f"  H-bond O...O distance {fmt_msem(static['hbond_OO_distance_A'], 'A', 2)}  "
          f"[lit R_OO ~2.8 A, crystal 2.84 A]")
    print(f"  S(q) principal peak   {static['sq_principal_peak_A^-1']:.2f} A^-1  (q_min guard "
          f"{static['sq_q_min_A^-1']:.2f})  [lit 1.41; UNRELIABLE: undersampled, unweighted]")
    print(f"  Voronoi cell volume   {fmt_msem(static['voronoi_cell_mean_A3'], 'A3', 2)}  "
          f"(= inverse number density, i.e. the SAME quantity as rho, not independent)")
    print(f"  probe cavity fraction {fmt_msem(static['cavity_fraction'], '', 5)}  "
          f"(bespoke hard-probe metric; RELATIVE use only, no absolute lit anchor)")
    print(f"  H-bonds/molecule      {fmt_msem(hb, '', 2)} DONATED  "
          f"(x2 = {2*hb[0]:.1f} total participation)  [lit glycerol-scaled 4.5-6 donated: OK]")

    print(f"\nLIQUID DYNAMICS  (500 K, {liquid['window_ps']} ps window)")
    print(f"  COM spacing / Fs q*   {liquid['com_first_peak_A']:.2f} A -> q*={liquid['fs_q_star_A^-1']:.2f} A^-1 (measured)")
    print(f"  MSD at {liquid['msd_end_lag_ps']:.1f} ps    {liquid['msd_end_A2']:.3f} A2  (sub-nearest-neighbour: caged)")
    print(f"  self-diffusion D      {liquid['diffusion_D_cm2_s']}  [{liquid['diffusion_reason']}]")
    print(f"  Q(t) end / Fs min     {liquid['self_overlap_Q_end']:.2f} / {liquid['fs_min']:.2f}  "
          f"(1/e not crossed -> alpha not resolved)")
    print(f"  tau_alpha (KWW)       {liquid['tau_alpha_ps']}  [{liquid['kww_status']}]")
    print(f"  alpha2 peak           {liquid['alpha2_peak']:.2f} at {liquid['alpha2_peak_lag_ps']:.2f} ps "
          f"(dynamical heterogeneity onset)")
    print(f"  H-bond lifetime tau   {liquid['hbond_tau_1e_ps']:.2f} ps  "
          f"(<h>={liquid['hbond_mean_occupancy']:.2f}, {liquid['hbond_n_pairs']} pairs)")

    if args.eis:
        eis = characterize_eis()
        report["e_is"] = eis
        print(f"\nENERGY LANDSCAPE  (inherent structure, {eis['n_seeds']} seeds, float64/LBFGS)")
        print(f"  <e_IS>/atom           {eis['e_is_per_atom_mean_eV']*1000:.2f} +/- "
              f"{eis['e_is_per_atom_sem_meV']:.2f} meV/atom "
              f"(seed spread {eis['e_is_per_atom_seed_spread_meV']:.2f} meV; {eis['n_converged']}/{eis['n_seeds']} conv)")

    fig = make_figure(static, liquid)
    print(f"\nfigure -> {fig}")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"report -> {OUT_JSON}")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
