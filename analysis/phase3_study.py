"""Phase 3 study: extract the maximum physics from the cooling-rate ladder.

Beyond the (noisy) glass-transition temperature, a melt-quench ladder carries
several ROBUST observables. This script reads the six per-rate quench curves
(runs/phase3c/sorbitol_quench_r*.csv) and reports, per cooling rate:

* rho_liquid / rho_glass  -- density of the melt (500 K) and of the glass (150 K)
* E_glass                 -- potential energy per atom of the glass (how deep in
                             the energy landscape the quench settled = stability)
* Tg (energy & density)   -- the fragile two-line-intersection estimate
* Cv_liquid / Cv_glass    -- dE/dT on each branch (a heat-capacity proxy); the
                             liquid > glass step is the calorimetric Tg signature
* alpha_liquid/glass      -- volumetric thermal expansivity -(1/rho)drho/dT; the
                             liquid > glass step is the dilatometric Tg signature
* T_overshoot             -- mean |T_measured - T_setpoint|; large at fast rates =
                             the thermostat cannot hold T = under-equilibration

It writes two figures:
  figures/phase3/phase3_study_curves.png   -- the raw E-T and rho-T quench curves
  figures/phase3/phase3_study_derived.png  -- the robust cooling-rate trends

Run (from repo root, inside the `md` env):
    python analysis/phase3_study.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from mdtools.tg import estimate_tg  # noqa: E402

RUN = Path("runs/phase3c")
NAME = "sorbitol"
RATES = [200, 100, 50, 20, 10, 5]
# Branch windows chosen to avoid the transition zone (~280-380 K).
LIQ = (400.0, 500.0)
GLASS = (150.0, 250.0)
BOUNDS = (150.0, 500.0)
CONTRAST = 0.10


def load(tag: str):
    T, R, E, Tk = [], [], [], []
    with open(RUN / f"{NAME}_quench_{tag}.csv") as fh:
        for r in csv.DictReader(fh):
            T.append(float(r["T_set"]))
            R.append(float(r["density_g_cm3"]))
            E.append(float(r["epot_per_atom"]))
            Tk.append(float(r["T_K"]))
    return tuple(np.array(x) for x in (T, R, E, Tk))


def branch(T, y, win):
    m = (T >= win[0]) & (T <= win[1])
    s, b = np.polyfit(T[m], y[m], 1)
    return s


def analyse():
    data, rows = {}, []
    for q in RATES:
        tag = f"r{q}"
        T, R, E, Tk = load(tag)
        data[q] = (T, R, E, Tk)
        rho_liq = R[T >= 480].mean()
        rho_glass = R[T <= 170].mean()
        e_glass = E[T <= 170].mean()
        cv_liq, cv_glass = branch(T, E, LIQ), branch(T, E, GLASS)
        a_liq = -branch(T, R, LIQ) / rho_liq
        a_glass = -branch(T, R, GLASS) / rho_glass
        overshoot = float(np.mean(np.abs(Tk - T)))
        tg_e, _, _ = estimate_tg(T, E, t_bounds=BOUNDS, min_slope_contrast=CONTRAST)
        tg_r, _, _ = estimate_tg(T, R, t_bounds=BOUNDS, min_slope_contrast=CONTRAST)
        reliable = (10.0 / q) >= 0.3  # plateau hold >= 0.3 ps
        rows.append(dict(rate=q, rho_liq=rho_liq, rho_glass=rho_glass, e_glass=e_glass,
                         cv_liq=cv_liq, cv_glass=cv_glass, a_liq=a_liq, a_glass=a_glass,
                         overshoot=overshoot, tg_e=tg_e, tg_r=tg_r, reliable=reliable))
    return data, rows


def print_table(rows):
    print(f"\n{'rate':>5} {'reliable':>8} {'rho_liq':>8} {'rho_glass':>9} {'E_glass':>10} "
          f"{'Tg_E':>6} {'Tg_rho':>7} {'CvL/CvG':>9} {'aL/aG':>10} {'dTover':>7}")
    print("-" * 96)
    for r in rows:
        te = " -- " if r["tg_e"] is None else f"{r['tg_e']:4.0f}"
        tr = " -- " if r["tg_r"] is None else f"{r['tg_r']:4.0f}"
        print(f"{r['rate']:>5} {'yes' if r['reliable'] else 'NO':>8} "
              f"{r['rho_liq']:>8.4f} {r['rho_glass']:>9.4f} {r['e_glass']:>10.3f} "
              f"{te:>6} {tr:>7} {r['cv_liq']*1e4:>4.1f}/{r['cv_glass']*1e4:<4.1f} "
              f"{r['a_liq']*1e4:>4.1f}/{r['a_glass']*1e4:<4.1f} {r['overshoot']:>7.1f}")
    print("\nunits: rho g/cm3 | E eV/atom | Tg K | Cv=dE/dT (1e-4 eV/atom/K) | "
          "alpha=vol.expansivity (1e-4 /K) | dTover=mean|T_meas-T_set| K")


def fig_curves(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    cmap = plt.get_cmap("viridis")
    for i, q in enumerate(RATES):
        T, R, E, _ = data[q]
        c = cmap(i / (len(RATES) - 1))
        ax1.plot(T, E, "o-", ms=2.5, lw=0.8, color=c, label=f"{q} K/ps")
        ax2.plot(T, R, "o-", ms=2.5, lw=0.8, color=c, label=f"{q} K/ps")
    for ax, ylab, ttl in ((ax1, "potential energy (eV/atom)", "Energy vs T"),
                          (ax2, "density (g/cm$^3$)", "Density vs T")):
        ax.set_xlabel("temperature (K)")
        ax.set_ylabel(ylab)
        ax.set_title(ttl)
        ax.invert_xaxis()
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, title="cooling rate")
    ax1.axvspan(280, 380, color="grey", alpha=0.12)
    ax2.axvspan(280, 380, color="grey", alpha=0.12)
    fig.suptitle("Sorbitol melt-quench: raw quench curves (grey band ~ transition zone)")
    fig.tight_layout()
    out = Path("figures/phase3") / "phase3_study_curves.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def fig_derived(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q = np.array([r["rate"] for r in rows], float)
    logq = np.log10(q)
    rel = np.array([r["reliable"] for r in rows])
    e_glass = np.array([r["e_glass"] for r in rows])
    dE = (e_glass - e_glass.min()) * 1000.0  # meV/atom above the most stable glass
    rho_glass = np.array([r["rho_glass"] for r in rows])
    over = np.array([r["overshoot"] for r in rows])
    cvL = np.array([r["cv_liq"] for r in rows]) * 1e4
    cvG = np.array([r["cv_glass"] for r in rows]) * 1e4

    fig, ax = plt.subplots(2, 2, figsize=(12, 9))

    def scatter(a, y, ylab, ttl):
        a.scatter(logq[rel], y[rel], s=70, color="#1f77b4", zorder=5, label="reliable")
        a.scatter(logq[~rel], y[~rel], s=70, facecolors="none", edgecolors="crimson",
                  zorder=5, label="under-equilibrated")
        a.set_xlabel(r"$\log_{10}$ cooling rate (K/ps)")
        a.set_ylabel(ylab)
        a.set_title(ttl)
        a.grid(True, alpha=0.25)
        a.legend(fontsize=8)

    scatter(ax[0, 0], dE, "glass energy above most stable (meV/atom)",
            "Slower cooling -> deeper (more stable) glass")
    ax[0, 0].invert_yaxis()  # lower energy = better, put it up top
    scatter(ax[0, 1], rho_glass, "glass density (g/cm$^3$)",
            "Slower cooling -> denser glass")
    scatter(ax[1, 0], over, "mean |T$_{meas}$ - T$_{set}$| (K)",
            "Under-equilibration: thermostat can't hold T at fast rates")
    ax[1, 0].set_yscale("log")
    # Cv step
    ax[1, 1].scatter(logq[rel], cvL[rel], s=70, color="#d62728", label="liquid Cv (reliable)")
    ax[1, 1].scatter(logq[rel], cvG[rel], s=70, color="#2ca02c", label="glass Cv (reliable)")
    ax[1, 1].scatter(logq[~rel], cvL[~rel], s=55, facecolors="none", edgecolors="#d62728")
    ax[1, 1].scatter(logq[~rel], cvG[~rel], s=55, facecolors="none", edgecolors="#2ca02c")
    ax[1, 1].set_xlabel(r"$\log_{10}$ cooling rate (K/ps)")
    ax[1, 1].set_ylabel(r"dE/dT  (1e-4 eV/atom/K)")
    ax[1, 1].set_title("Heat-capacity proxy: liquid > glass (the Cp step)")
    ax[1, 1].grid(True, alpha=0.25)
    ax[1, 1].legend(fontsize=8)

    fig.suptitle("Robust cooling-rate trends from the sorbitol ladder", fontsize=13)
    fig.tight_layout()
    out = Path("figures/phase3") / "phase3_study_derived.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main() -> int:
    data, rows = analyse()
    print_table(rows)
    f1 = fig_curves(data)
    f2 = fig_derived(rows)
    print(f"\nfigures -> {f1}\n         {f2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
