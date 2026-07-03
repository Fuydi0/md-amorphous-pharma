"""Phase 4 validation gates: prove every analysis instrument on a KNOWN number
before it is ever used for a pressure conclusion (PLAN_phases4-7.md, P4).

Each gate reproduces a quantity whose answer we already know -- from analytic
construction, from a positive/negative control system, or from a prior project
result -- and PASSES only if the module lands on it. Nothing in ``src/mdtools``
should be trusted for a Phase-5 differential until this script is all-green.

Design choices
--------------
* Self-contained (no pytest in the ``md`` env): plain asserts, a tiny harness,
  a PASS/FAIL table, a JSON report, and a non-zero exit code on any failure.
* Fast CPU gates run by default (seconds). The e_IS calibration gate needs MACE
  on the GPU and is opt-in via ``--eis`` (minutes).
* Gates are calibrated to fail on real bugs, NOT on benign numerical scatter
  (per the revised plan: e.g. e_IS is judged on the DISTRIBUTION to a few
  meV/atom, not <1 meV/atom per snapshot).

Run (repo root, inside the ``md`` env):
    python scripts/phase4_validate.py           # CPU gates
    python scripts/phase4_validate.py --eis      # + e_IS GPU calibration
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ase.io import read  # noqa: E402

from mdtools import dynamics, freevolume, hbonds, stats, structure, trajutils  # noqa: E402
from mdtools.tg import estimate_tg  # noqa: E402

# --------------------------------------------------------------------------- #
# constants / data locations
# --------------------------------------------------------------------------- #
APM_SORBITOL = 26     # C6H14O6
APM_PARACETAMOL = 20  # C8H9NO2
M_SORBITOL = 182.17   # g/mol
N_AV = 6.02214076e23
EV_TO_J = 1.602176634e-19
# eV/atom/K  ->  J/g/K  for sorbitol (26 atoms per 182.17 g/mol molecule)
EV_PER_ATOM_K_TO_J_PER_G_K = EV_TO_J * (APM_SORBITOL * N_AV / M_SORBITOL)

GLASS_SNAP = ROOT / "runs/phase3/sorbitol_glass_150K.xyz"
GLASS_LADDER = [ROOT / f"runs/phase3c/sorbitol_glass_r{r}.xyz" for r in (5, 10, 20)]
LIQUID_TRAJ = ROOT / "runs/phase3/sorbitol_equil_npt.traj"   # 500 K, 241 frames
CRYSTAL_TRAJ = ROOT / "runs/phase2p5/mtk_npt.traj"           # paracetamol, 161 frames
QUENCH_CSVS = [ROOT / f"runs/phase3c/sorbitol_quench_r{r}.csv" for r in (20, 10, 5)]  # reliable rates

RNG = np.random.default_rng(0)


def load_atoms(path: Path):
    a = read(str(path))
    if not bool(np.all(a.pbc)):
        a.pbc = True
    if a.get_volume() <= 0:
        raise ValueError(f"{path} has no periodic cell")
    return a


# --------------------------------------------------------------------------- #
# gate harness
# --------------------------------------------------------------------------- #
class GateResult:
    def __init__(self, name, passed, detail, values=None):
        self.name = name
        self.passed = passed
        self.detail = detail
        self.values = values or {}


def run_gate(name, fn) -> GateResult:
    try:
        detail, values = fn()
        return GateResult(name, True, detail, values)
    except AssertionError as e:
        return GateResult(name, False, f"ASSERT: {e}")
    except Exception as e:  # noqa: BLE001
        return GateResult(name, False, f"{type(e).__name__}: {e}\n"
                          + "".join(traceback.format_exc().splitlines(True)[-3:]))


# --------------------------------------------------------------------------- #
# gate: trajutils MIC correctness
# --------------------------------------------------------------------------- #
def gate_com_mic():
    """A 2-atom molecule straddling a periodic face: COM must land NEAR the face,
    not at the box centre (the classic split-molecule bug)."""
    from ase import Atoms

    L = 10.0
    # two identical-mass atoms at x=0.2 and x=9.8 -> true separation is 0.4 (across
    # the boundary), so the MIC COM is at x~0.0, NOT x~5.0.
    a = Atoms("H2", positions=[[0.2, 5, 5], [9.8, 5, 5]], cell=[L, L, L], pbc=True)
    com = trajutils.molecular_com(a, atoms_per_mol=2, wrap=True)[0]
    dist_to_face = min(com[0], L - com[0])
    assert dist_to_face < 0.3, f"COM x={com[0]:.3f} not near boundary (naive bug -> ~5.0)"
    return f"split-molecule COM x={com[0]:.3f} (near face, MIC correct)", {"com_x": float(com[0])}


def gate_com_unwrap():
    """A particle drifting +0.3 L per frame (below L/2) must unwrap to a straight
    line of that slope, despite wrapping every ~3 frames."""
    from ase import Atoms

    L = 10.0
    F = 20
    step = 0.3 * L
    frames = []
    for i in range(F):
        x = (0.5 + i * step) % L
        frames.append(Atoms("H", positions=[[x, 5, 5]], cell=[L, L, L], pbc=True))
    coms, _ = trajutils.com_trajectory_unwrapped(frames, atoms_per_mol=1)
    total = coms[-1, 0, 0] - coms[0, 0, 0]
    expected = (F - 1) * step
    assert abs(total - expected) < 1e-6, f"unwrapped drift {total:.3f} != {expected:.3f}"
    return f"unwrapped drift {total:.2f} A == expected {expected:.2f} A", {"drift": float(total)}


# --------------------------------------------------------------------------- #
# gate: MSD + diffusion
# --------------------------------------------------------------------------- #
def gate_msd_free_particle():
    """Synthetic 3D random walk with known D: slope-1 diffusive regime and the
    Einstein relation must recover D within ~15%."""
    from ase import Atoms

    N, F = 80, 400
    L = 1.0e4          # huge box -> no wrapping of the (bounded) walk
    s = 0.5            # per-dimension per-step std (A)
    dt_ps = 1.0
    D_true_A2_ps = s * s / (2.0 * dt_ps)   # = 0.125

    pos0 = RNG.uniform(0.4 * L, 0.6 * L, size=(N, 3))
    disp = RNG.normal(0.0, s, size=(F, N, 3))
    disp = np.cumsum(disp, axis=0)
    frames = []
    for i in range(F):
        p = pos0 + disp[i]
        frames.append(Atoms("H" * N, positions=p, cell=[L, L, L], pbc=True))

    m = dynamics.msd(frames, atoms_per_mol=1, dt_fs=dt_ps * 1000.0, max_lag_frac=0.4)
    D = dynamics.diffusion_coefficient(m)
    assert D["D_cm2_s"] is not None, f"no diffusive regime found: {D['reason']}"
    D_rec_A2_ps = D["D_cm2_s"] / 1e-4
    rel = abs(D_rec_A2_ps - D_true_A2_ps) / D_true_A2_ps
    assert rel < 0.15, f"D recovered {D_rec_A2_ps:.4f} vs true {D_true_A2_ps:.4f} (rel {rel:.2f})"
    assert 0.9 <= D["loglog_slope"] <= 1.1, f"log-log slope {D['loglog_slope']:.3f} not ~1"
    return (f"D_rec={D_rec_A2_ps:.4f} A2/ps vs true {D_true_A2_ps:.4f} (rel {rel*100:.0f}%), "
            f"slope={D['loglog_slope']:.2f}"), {"D_rec_A2_ps": D_rec_A2_ps, "D_true_A2_ps": D_true_A2_ps}


def gate_msd_crystal_arrested():
    """Paracetamol crystal: molecules vibrate but do NOT diffuse -> the gated
    estimator must refuse D (arrested)."""
    frames = trajutils.read_frames(str(CRYSTAL_TRAJ))
    m = dynamics.msd(frames, atoms_per_mol=APM_PARACETAMOL, dt_fs=25.0, max_lag_frac=0.5)
    D = dynamics.diffusion_coefficient(m)
    ok = (D["D_cm2_s"] is None) or (D["D_cm2_s"] < 1e-7)
    assert ok, f"crystal reported diffusive D={D['D_cm2_s']} (should be None/~0)"
    msd_end = float(m["msd_A2"][-1])
    return (f"crystal D={D['D_cm2_s']} ({D['reason']}); plateau MSD_end={msd_end:.2f} A2"), \
        {"D": D["D_cm2_s"], "msd_end_A2": msd_end}


def gate_msd_growth_vs_arrest():
    """The physically meaningful liquid-vs-crystal discriminator is MSD SHAPE, not
    absolute magnitude: the 500 K liquid MSD GROWS with lag (mobile/relaxing),
    while the crystal MSD is FLAT/non-growing (COM libration in its lattice cage,
    an arrested amplitude). Comparing absolute MSD is meaningless -- the crystal's
    vibrational amplitude (~1.2 A2) exceeds the liquid's small 3-ps creep (~0.7 A2)
    even though only the liquid is actually relaxing."""
    liq = trajutils.read_frames(str(LIQUID_TRAJ))
    m_liq = dynamics.msd(liq, atoms_per_mol=APM_SORBITOL, dt_fs=25.0, max_lag_frac=0.5)
    cry = trajutils.read_frames(str(CRYSTAL_TRAJ))
    m_cry = dynamics.msd(cry, atoms_per_mol=APM_PARACETAMOL, dt_fs=25.0, max_lag_frac=0.5)
    k = 10  # common short-lag reference (~0.3 ps at dt=25 fs, loginterval)
    liq_growth = float(m_liq["msd_A2"][-1] / m_liq["msd_A2"][k])
    cry_growth = float(m_cry["msd_A2"][-1] / m_cry["msd_A2"][k])
    assert liq_growth > 1.5, f"liquid MSD did not grow (ratio {liq_growth:.2f}) -- not mobile"
    assert cry_growth < 1.2, f"crystal MSD grew (ratio {cry_growth:.2f}) -- not arrested"
    return (f"liquid MSD grows x{liq_growth:.1f} (mobile), crystal x{cry_growth:.2f} (arrested)"), \
        {"liq_growth": liq_growth, "cry_growth": cry_growth}


# --------------------------------------------------------------------------- #
# gate: Steinhardt q6 (FCC positive control vs glass)
# --------------------------------------------------------------------------- #
def gate_steinhardt_fcc():
    """Perfect FCC: q6_mean ~ 0.575 with a NARROW spread (the positive control)."""
    from ase.build import bulk

    fcc = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((4, 4, 4))
    s = structure.steinhardt(fcc, l=6, n_neighbors=12)
    assert abs(s["q6_mean"] - 0.575) < 0.03, f"FCC q6_mean={s['q6_mean']:.3f} != ~0.575"
    assert s["q6_std"] < 0.05, f"FCC q6_std={s['q6_std']:.3f} not tight"
    cls = structure.classify_amorphous(fcc, atoms_per_mol=1)
    assert cls["amorphous"] is False, "FCC misclassified as amorphous"
    return f"FCC q6={s['q6_mean']:.3f}+/-{s['q6_std']:.3f}, classified crystalline", \
        {"q6_mean": s["q6_mean"], "q6_std": s["q6_std"]}


def gate_steinhardt_glass():
    """Sorbitol glass: LOWER q6 with a BROAD spread; classified amorphous."""
    a = load_atoms(GLASS_SNAP)
    s = structure.steinhardt(a, l=6, n_neighbors=12, atoms_per_mol=APM_SORBITOL)
    assert s["q6_mean"] < 0.40, f"glass q6_mean={s['q6_mean']:.3f} too high"
    assert s["q6_std"] > 0.05, f"glass q6_std={s['q6_std']:.3f} too tight for a glass"
    cls = structure.classify_amorphous(a, atoms_per_mol=APM_SORBITOL)
    assert cls["amorphous"] is True, "glass misclassified as crystalline"
    return f"glass q6={s['q6_mean']:.3f}+/-{s['q6_std']:.3f}, classified amorphous", \
        {"q6_mean": s["q6_mean"], "q6_std": s["q6_std"]}


# --------------------------------------------------------------------------- #
# gate: g(r) regression + S(q) finite-size guard
# --------------------------------------------------------------------------- #
def gate_rdf_regression():
    """All-atom g(r) of the glass has recovered to ~1 by ~3 A (prior Phase-3
    box-size check) and shows no crystalline far peaks."""
    a = load_atoms(GLASS_SNAP)
    r = structure.rdf_all(a, bins=200)
    rr, gg = r["r"], r["g"]
    band = (rr >= 2.8) & (rr <= 3.2)
    g_3 = float(np.mean(gg[band]))
    assert 0.7 < g_3 < 1.4, f"g(r~3A)={g_3:.2f} not near 1 (exclusion hole not filled)"
    far = gg[rr > 5.0]
    assert far.max() < 1.6, f"far g(r) peak {far.max():.2f} too crystalline"
    return f"g(2.8-3.2A)={g_3:.2f} ~1, max far peak {far.max():.2f}", {"g_3A": g_3}


def gate_sq_finite_size_guard():
    """S(q) must flag q_min ~ 2pi/L and mask the sub-q_min blind spot."""
    a = load_atoms(GLASS_SNAP)
    L = float(np.max(a.cell.lengths()))
    sq = structure.structure_factor(a, q_max=8.0, bins=120)
    expected_qmin = 2.0 * np.pi / L
    assert abs(sq["q_min"] - expected_qmin) < 1e-6, "q_min mismatch"
    assert not sq["trust_mask"][sq["q"] < sq["q_min"]].any(), "blind spot not masked"
    assert sq["q_trust"].min() >= sq["q_min"], "trusted q below q_min"
    return f"q_min={sq['q_min']:.3f} A^-1 (L={L:.1f} A), blind spot masked", \
        {"q_min": sq["q_min"]}


# --------------------------------------------------------------------------- #
# gate: free volume
# --------------------------------------------------------------------------- #
def gate_voronoi_tiling():
    """Voronoi cells must tile the box: sum of cell volumes == box volume."""
    a = load_atoms(GLASS_SNAP)
    v = freevolume.voronoi_cell_volumes(a, atoms_per_mol=APM_SORBITOL)
    rel = abs(v["total"] - v["box_volume"]) / v["box_volume"]
    assert rel < 1e-3, f"Voronoi sum {v['total']:.1f} != box {v['box_volume']:.1f} (rel {rel:.1e})"
    return f"sum(cells)={v['total']:.1f} A3 == box {v['box_volume']:.1f} A3 (rel {rel:.1e})", \
        {"rel_err": rel, "mean_cell": v["mean"]}


def gate_probe_cavities():
    """Grid-probe cavity analysis returns a physical fraction in [0,1)."""
    a = load_atoms(GLASS_SNAP)
    c = freevolume.grid_probe_cavities(a, r_probe=1.2, grid_spacing=0.4)
    f = c["cavity_fraction"]
    assert 0.0 <= f < 1.0, f"cavity_fraction {f} out of [0,1)"
    return f"cavity_fraction={f:.4f}, n_cavities={c['n_cavities']}", {"cavity_fraction": f}


# --------------------------------------------------------------------------- #
# gate: hydrogen-bond topology
# --------------------------------------------------------------------------- #
def gate_hbond_topology():
    """Sorbitol has exactly 6 hydroxyls -> 6 donor O-H and 6 acceptor O per
    molecule (96 each for the 16-molecule box)."""
    a = load_atoms(GLASS_SNAP)
    n_mol = len(a) // APM_SORBITOL
    da = hbonds.find_donors_acceptors(a)
    assert len(da["donor_OH"]) == 6 * n_mol, f"{len(da['donor_OH'])} donors != {6*n_mol}"
    assert len(da["acceptor_O"]) == 6 * n_mol, f"{len(da['acceptor_O'])} acceptors != {6*n_mol}"
    cnt = hbonds.count_hbonds(a, atoms_per_mol=APM_SORBITOL)
    pm = cnt["per_molecule_mean"]
    assert 1.0 <= pm <= 8.0, f"H-bonds/molecule {pm:.2f} implausible"
    return (f"{len(da['donor_OH'])} donors, {len(da['acceptor_O'])} acceptors "
            f"({n_mol} mol); {pm:.1f} H-bonds/mol"), {"donors": len(da["donor_OH"]), "hb_per_mol": pm}


def gate_hbond_lifetime_runs():
    """H-bond intermittent correlation on the liquid: C(0)=1, decays, tracks pairs."""
    liq = trajutils.read_frames(str(LIQUID_TRAJ), stop=120)
    lt = hbonds.hbond_lifetime(liq, atoms_per_mol=APM_SORBITOL, dt_fs=25.0, intermittent=True)
    assert abs(lt["C_t"][0] - 1.0) < 1e-9, "C(0) != 1"
    assert lt["n_pairs_tracked"] > 0, "no H-bond pairs tracked"
    assert lt["mean_h"] > 0.0, "mean occupancy zero"
    return (f"C(0)=1, {lt['n_pairs_tracked']} pairs, <h>={lt['mean_h']:.2f}, "
            f"tau_1e={lt['tau_1e_ps']}"), {"n_pairs": lt["n_pairs_tracked"], "mean_h": lt["mean_h"]}


# --------------------------------------------------------------------------- #
# gate: statistics (block averaging, autocorr, paired, power)
# --------------------------------------------------------------------------- #
def _ar1(n, phi, rng):
    x = np.empty(n)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal() * np.sqrt(1 - phi * phi)
    return x


def gate_block_average():
    """Flyvbjerg-Petersen: on a correlated AR(1) series the plateau SEM must be
    LARGER than the naive SEM (correlation inflates the error bar)."""
    x = _ar1(8192, 0.9, RNG)
    b = stats.block_average(x)
    assert b["sem_ratio"] > 1.5, f"sem_ratio {b['sem_ratio']:.2f} not >1.5 for phi=0.9"
    assert abs(b["mean"]) < 5 * b["sem"], "mean implausibly far from 0"
    return f"AR(1) phi=0.9: sem_plateau/sem_naive={b['sem_ratio']:.1f} (>1)", \
        {"sem_ratio": b["sem_ratio"]}


def gate_autocorr_time():
    """tau_int ~ 1 for white noise, ~ (1+phi)/(1-phi)=19 for AR(1) phi=0.9."""
    white = RNG.normal(size=8192)
    tw = stats.integrated_autocorr_time(white)
    corr = _ar1(16384, 0.9, RNG)
    tc = stats.integrated_autocorr_time(corr)
    assert tw < 2.5, f"white-noise tau_int {tw:.2f} not ~1"
    assert tc > 5.0, f"AR(1) tau_int {tc:.2f} not large"
    return f"tau_int: white={tw:.2f} (~1), AR(1)phi.9={tc:.1f} (large)", \
        {"tau_white": tw, "tau_ar1": tc}


def gate_paired_difference():
    """Paired design recovers a known +0.5 shift with a significant p-value."""
    ref = RNG.normal(0, 1, size=10)
    treated = ref + 0.5 + RNG.normal(0, 0.1, size=10)   # paired shift, low paired noise
    p = stats.paired_difference(treated, ref)
    assert abs(p["mean_delta"] - 0.5) < 0.15, f"mean_delta {p['mean_delta']:.3f} != 0.5"
    assert p["p_value"] < 0.05, f"p={p['p_value']:.3f} not significant"
    return f"mean_delta={p['mean_delta']:.3f} (~0.5), p={p['p_value']:.1e}, snr={p['snr']:.1f}", \
        {"mean_delta": p["mean_delta"], "p": p["p_value"]}


def gate_power_analysis():
    """n_pairs_for_effect: ~10 when effect==sigma (the (1.96+0.84)^2+pad rule);
    monotonically MORE pairs for a smaller effect."""
    n_equal = stats.n_pairs_for_effect(sigma_delta=1.0, effect=1.0)
    n_small = stats.n_pairs_for_effect(sigma_delta=1.0, effect=0.5)
    assert 9 <= n_equal <= 11, f"n(effect=sigma)={n_equal} not ~10"
    assert n_small > n_equal, "smaller effect did not need more pairs"
    return f"n(eff=sigma)={n_equal} (~10), n(eff=sigma/2)={n_small} (>{n_equal})", \
        {"n_equal": n_equal, "n_small": n_small}


# --------------------------------------------------------------------------- #
# gate: KWW fit recovery
# --------------------------------------------------------------------------- #
def gate_kww_recovery():
    """Fit A exp(-(t/tau)^beta) to a synthetic curve with known tau, beta."""
    t = np.linspace(0.0, 40.0, 200)
    tau_true, beta_true, A_true = 5.0, 0.6, 1.0
    y = A_true * np.exp(-(t / tau_true) ** beta_true)
    fit = dynamics.kww_fit(t, y)
    assert fit["ok"], f"KWW fit failed: {fit['reason']}"
    assert abs(fit["tau_ps"] - tau_true) / tau_true < 0.10, f"tau {fit['tau_ps']:.2f} != {tau_true}"
    assert abs(fit["beta"] - beta_true) < 0.08, f"beta {fit['beta']:.2f} != {beta_true}"
    return f"KWW recovered tau={fit['tau_ps']:.2f} (5.0), beta={fit['beta']:.2f} (0.6)", \
        {"tau": fit["tau_ps"], "beta": fit["beta"]}


# --------------------------------------------------------------------------- #
# gate: DeltaCp reproduction anchor (reproducibility, not ground truth)
# --------------------------------------------------------------------------- #
def gate_delta_cp_anchor():
    """Re-extract the calorimetric Cp step from the quench ladder: the liquid
    branch dE/dT exceeds the glass branch, and the converted DeltaCp is an O(1)
    J/g/K of the right sign. This is a REPRODUCIBILITY anchor (target ~0.89 is a
    prior MD number, not an experimental ground truth)."""
    import csv

    LIQ, GLASS = (400.0, 500.0), (150.0, 250.0)

    def branch_slope(T, y, win):
        m = (T >= win[0]) & (T <= win[1])
        return float(np.polyfit(T[m], y[m], 1)[0])

    dcps = []
    for path in QUENCH_CSVS:
        T, E = [], []
        with open(path) as fh:
            for row in csv.DictReader(fh):
                T.append(float(row["T_set"]))
                E.append(float(row["epot_per_atom"]))
        T, E = np.array(T), np.array(E)
        cv_liq = branch_slope(T, E, LIQ)      # eV/atom/K
        cv_glass = branch_slope(T, E, GLASS)
        dcp = (cv_liq - cv_glass) * EV_PER_ATOM_K_TO_J_PER_G_K
        dcps.append(dcp)
    dcps = np.array(dcps)
    mean, std = float(dcps.mean()), float(dcps.std(ddof=1))
    assert (dcps > 0).all(), f"DeltaCp not all positive (liquid<glass?): {dcps}"
    assert 0.4 < mean < 1.4, f"DeltaCp mean {mean:.2f} J/g/K outside O(1) band"
    return (f"DeltaCp={mean:.2f}+/-{std:.2f} J/g/K over {len(dcps)} reliable rates "
            f"(anchor ~0.89)"), {"delta_cp_mean": mean, "delta_cp_std": std, "per_rate": dcps.tolist()}


# --------------------------------------------------------------------------- #
# gate: e_IS calibration (GPU / MACE; opt-in)
# --------------------------------------------------------------------------- #
def gate_eis_calibration():
    """Inherent-structure energy is minimiser-robust and the production minimiser
    is efficient. Three checks (per revised plan: judge the DISTRIBUTION to a few
    meV/atom, not each snapshot to <1 meV/atom):

    1. LBFGS (the fast production minimiser) reaches an inherent structure on ALL
       glass snapshots -> a usable e_IS distribution with an honest SEM.
    2. Robustness: FIRE on a shared snapshot lands in the SAME basin as LBFGS to a
       few meV/atom (proves the answer is not a minimiser artefact). Calibration
       finding: FIRE needs ~2000+ steps to reach fmax=1e-3 on 416 atoms; LBFGS
       reaches the same basin in ~400 -> ~5x cheaper for identical physics.
    3. float32 vs float64: report the gap so the dtype choice for P5 is evidence-based.
    """
    from mdtools import landscape
    from mdtools.potentials import make_mace_off_calc

    snaps = [load_atoms(p) for p in GLASS_LADDER]  # 3 independent glasses

    calc64 = make_mace_off_calc(model="medium", device="cuda", default_dtype="float64")
    # 1. distribution via the fast minimiser
    lb = landscape.sample_inherent_structures(snaps, calc64, minimizer="LBFGS", steps=2000)
    assert lb["n_converged"] == len(snaps), \
        f"LBFGS converged on only {lb['n_converged']}/{len(snaps)} snapshots"
    lb1 = lb["per_frame"][0]

    # 2. robustness: FIRE on the shared snapshot (generous budget) must agree
    fire1 = landscape.inherent_structure(snaps[0], calc64, minimizer="FIRE", steps=3500)
    assert fire1["converged"], f"FIRE not converged in 3500 steps (fmax={fire1['fmax_final_eV_per_A']:.1e})"
    d_meV = abs(fire1["e_is_per_atom_eV"] - lb1["e_is_per_atom_eV"]) * 1000.0
    assert d_meV < 3.0, f"FIRE vs LBFGS e_IS differ {d_meV:.3f} meV/atom (>3) -- minimiser artefact"

    # 3. float32 vs float64 on the shared snapshot (LBFGS)
    calc32 = make_mace_off_calc(model="medium", device="cuda", default_dtype="float32")
    is32 = landscape.inherent_structure(snaps[0], calc32, minimizer="LBFGS", steps=2000)
    d32_meV = abs(lb1["e_is_per_atom_eV"] - is32["e_is_per_atom_eV"]) * 1000.0

    return (f"LBFGS conv {lb['n_converged']}/{len(snaps)} ({lb1['n_steps']} steps); "
            f"FIRE agrees to {d_meV:.3f} meV/atom ({fire1['n_steps']} steps); "
            f"f32-f64 gap {d32_meV:.3f} meV/atom; "
            f"<e_IS>={lb['e_is_per_atom_mean_eV']*1000:.2f}+/-{lb['e_is_per_atom_sem_eV']*1000:.2f} meV/atom"), \
        {"fire_lbfgs_meV": d_meV, "f32_f64_meV": d32_meV,
         "lbfgs_steps": lb1["n_steps"], "fire_steps": fire1["n_steps"],
         "e_is_mean_meV_atom": lb["e_is_per_atom_mean_eV"] * 1000.0,
         "e_is_sem_meV_atom": lb["e_is_per_atom_sem_eV"] * 1000.0}


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
CPU_GATES = [
    ("trajutils: split-molecule COM (MIC)", gate_com_mic),
    ("trajutils: time-unwrap continuity", gate_com_unwrap),
    ("MSD: free particle slope-1 + D", gate_msd_free_particle),
    ("MSD: crystal arrested (D~0)", gate_msd_crystal_arrested),
    ("MSD: liquid grows vs crystal arrested", gate_msd_growth_vs_arrest),
    ("Steinhardt: FCC positive control", gate_steinhardt_fcc),
    ("Steinhardt: glass amorphous", gate_steinhardt_glass),
    ("g(r): glass recovers to 1 by ~3A", gate_rdf_regression),
    ("S(q): finite-size q_min guard", gate_sq_finite_size_guard),
    ("free vol: Voronoi tiles box", gate_voronoi_tiling),
    ("free vol: probe cavities physical", gate_probe_cavities),
    ("H-bond: sorbitol 6-OH topology", gate_hbond_topology),
    ("H-bond: lifetime correlation runs", gate_hbond_lifetime_runs),
    ("stats: block-average SEM inflation", gate_block_average),
    ("stats: autocorrelation time", gate_autocorr_time),
    ("stats: paired difference", gate_paired_difference),
    ("stats: power analysis n_pairs", gate_power_analysis),
    ("KWW: recover tau, beta", gate_kww_recovery),
    ("DeltaCp: reproduce ~0.89 J/g/K", gate_delta_cp_anchor),
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 4 validation gates")
    ap.add_argument("--eis", action="store_true", help="also run the e_IS GPU/MACE calibration")
    args = ap.parse_args()

    gates = list(CPU_GATES)
    if args.eis:
        gates.append(("e_IS: FIRE vs LBFGS + f32/f64 (GPU)", gate_eis_calibration))

    print(f"\nPhase 4 validation gates  ({len(gates)} gates)\n" + "=" * 66)
    results = []
    for name, fn in gates:
        res = run_gate(name, fn)
        results.append(res)
        mark = "PASS" if res.passed else "FAIL"
        print(f"[{mark}] {name}")
        print(f"       {res.detail}")

    n_pass = sum(r.passed for r in results)
    n_fail = len(results) - n_pass
    print("=" * 66)
    print(f"{n_pass}/{len(results)} gates passed" + (f", {n_fail} FAILED" if n_fail else " — all green"))

    report = {
        "n_gates": len(results),
        "n_pass": n_pass,
        "n_fail": n_fail,
        "gates": [{"name": r.name, "passed": r.passed, "detail": r.detail, "values": r.values}
                  for r in results],
    }
    out = ROOT / "runs/phase4/validation_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    import json
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"report -> {out}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
