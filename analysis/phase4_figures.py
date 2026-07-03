"""Phase 4 explanatory figure set — self-documenting, JSON-only.

Purpose
-------
Regenerate a *teaching* set of Phase-4 figures from the two committed result
files alone:

    runs/phase4/validation_report.json      (the 20+1 instrument gates)
    runs/phase4/characterization.json        (the sorbitol glass + 500 K liquid)

Design choice: this script depends ONLY on ``json`` + ``numpy`` + ``matplotlib``.
No MACE, no GPU, no trajectory files. That is deliberate so it can be re-run
months from now to remind us what Phase 4 established, without rebuilding the
heavy WSL2/MACE environment. Every figure carries its own physics explanation as
on-plot annotations (French), so each PNG is understandable on its own.

Figures written to figures/:
  phase4_fig1_validation_scorecard.png   -- how each instrument was proven
  phase4_fig2_gr_annotated.png           -- g(r): the amorphous fingerprint
  phase4_fig3_sq_finite_size.png         -- S(q) and the finite-size blind spot
  phase4_fig4_steinhardt_discriminator.png -- q6: crystal vs glass
  phase4_fig5_density_overdensification.png -- MACE over-densifies the glass
  phase4_fig6_dynamics_frozen.png        -- why the glass dynamics is inaccessible
  phase4_fig7_capabilities_map.png       -- what we CAN and CANNOT measure

Run (from repo root; any python with numpy+matplotlib, e.g. the `md` env):
    python analysis/phase4_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures" / "phase4"
VALID = ROOT / "runs/phase4/validation_report.json"
CHARAC = ROOT / "runs/phase4/characterization.json"

CRYSTAL_RHO = 1.49          # g/cm3, sorbitol crystal (reference)
GREEN = "#2ca02c"
BLUE = "#1f77b4"
GREY = "#7f7f7f"
RED = "#d62728"
PURPLE = "#9467bd"
ORANGE = "#ff7f0e"


def load():
    valid = json.loads(VALID.read_text(encoding="utf-8"))
    charac = json.loads(CHARAC.read_text(encoding="utf-8"))
    return valid, charac


# --------------------------------------------------------------------------- #
# Figure 1 — validation scorecard: how each instrument was proven
# --------------------------------------------------------------------------- #
# Curated French one-liners keyed by the gate name in the JSON. The PASS/FAIL
# state and the count are read from the JSON, so this cannot silently lie.
GATE_LABELS = {
    "trajutils: split-molecule COM (MIC)":
        "COM d'une molecule a cheval sur le bord : correct (bug classique evite)",
    "trajutils: time-unwrap continuity":
        "trajectoire depliee : derive 57 A = valeur attendue",
    "MSD: free particle slope-1 + D":
        "marche aleatoire connue : D retrouve a 6 %, pente 1",
    "MSD: crystal arrested (D~0)":
        "cristal : diffusion refusee (arrete) — pas de faux D",
    "MSD: liquid grows vs crystal arrested":
        "liquide croit x3.3, cristal x0.8 : bonne discrimination",
    "Steinhardt: FCC positive control":
        "cristal FCC parfait : q6 = 0.575 (controle positif)",
    "Steinhardt: glass amorphous":
        "verre : q6 = 0.32 large -> classe amorphe",
    "g(r): glass recovers to 1 by ~3A":
        "g(r) revient a 1 des ~3 A : aucun pic cristallin lointain",
    "S(q): finite-size q_min guard":
        "S(q) : angle mort q_min = 0.42 A^-1 detecte et masque",
    "free vol: Voronoi tiles box":
        "cellules de Voronoi pavent la boite (erreur 1e-8)",
    "free vol: probe cavities physical":
        "fraction de cavite physique, dans [0,1)",
    "H-bond: sorbitol 6-OH topology":
        "6 -OH -> 96 donneurs / 96 accepteurs (16 molecules)",
    "H-bond: lifetime correlation runs":
        "correlation de liaison H : C(0)=1, decroit correctement",
    "stats: block-average SEM inflation":
        "SEM corrige du bruit correle x4.3 (Flyvbjerg-Petersen)",
    "stats: autocorrelation time":
        "temps d'autocorrelation : bruit blanc ~1, correle ~22",
    "stats: paired difference":
        "test apparie : decalage +0.5 connu retrouve (p < 1e-6)",
    "stats: power analysis n_pairs":
        "puissance stat. : ~10 paires pour un effet = 1 sigma",
    "KWW: recover tau, beta":
        "ajustement KWW : tau=5.0 et beta=0.6 exacts",
    "DeltaCp: reproduce ~0.89 J/g/K":
        "saut calorimetrique dCp = 0.89 J/g/K reproduit",
    "e_IS: FIRE vs LBFGS + f32/f64 (GPU)":
        "energie e_IS : FIRE et LBFGS d'accord a 0.001 meV/atome",
}

GATE_GROUPS = [
    ("Geometrie des trajectoires", [
        "trajutils: split-molecule COM (MIC)",
        "trajutils: time-unwrap continuity"]),
    ("Dynamique (MSD / diffusion)", [
        "MSD: free particle slope-1 + D",
        "MSD: crystal arrested (D~0)",
        "MSD: liquid grows vs crystal arrested"]),
    ("Ordre local & structure", [
        "Steinhardt: FCC positive control",
        "Steinhardt: glass amorphous",
        "g(r): glass recovers to 1 by ~3A",
        "S(q): finite-size q_min guard"]),
    ("Volume libre", [
        "free vol: Voronoi tiles box",
        "free vol: probe cavities physical"]),
    ("Liaisons hydrogene", [
        "H-bond: sorbitol 6-OH topology",
        "H-bond: lifetime correlation runs"]),
    ("Statistiques", [
        "stats: block-average SEM inflation",
        "stats: autocorrelation time",
        "stats: paired difference",
        "stats: power analysis n_pairs"]),
    ("Ajustement & thermodynamique", [
        "KWW: recover tau, beta",
        "DeltaCp: reproduce ~0.89 J/g/K",
        "e_IS: FIRE vs LBFGS + f32/f64 (GPU)"]),
]


def fig1_scorecard(valid):
    by_name = {g["name"]: g for g in valid["gates"]}
    n_pass, n_gates = valid["n_pass"], valid["n_gates"]

    fig, ax = plt.subplots(figsize=(13, 10))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # count rows (group headers + gate rows) to lay out vertically
    total_rows = sum(1 + len(names) for _, names in GATE_GROUPS)
    y = 0.955
    dy = 0.90 / (total_rows + 1)

    ax.text(0.5, 0.985,
            "Phase 4 — chaque instrument prouve sur une reponse CONNUE avant tout usage",
            ha="center", va="center", fontsize=14, fontweight="bold")
    ax.text(0.5, 0.958, f"{n_pass}/{n_gates} portes de validation passees "
            f"(vert = OK). Aucun instrument ne sert a une conclusion tant que ce n'est pas tout vert.",
            ha="center", va="center", fontsize=10, color="#333333")

    y = 0.925
    for group, names in GATE_GROUPS:
        ax.text(0.015, y, group, ha="left", va="center",
                fontsize=11, fontweight="bold", color="#111111")
        y -= dy
        for name in names:
            g = by_name.get(name, {"passed": False})
            ok = g.get("passed", False)
            badge = "✓" if ok else "✗"
            col = GREEN if ok else RED
            # status badge
            ax.add_patch(FancyBboxPatch((0.05, y - 0.011), 0.028, 0.022,
                         boxstyle="round,pad=0.002", linewidth=0,
                         facecolor=col, alpha=0.9, transform=ax.transAxes))
            ax.text(0.064, y, badge, ha="center", va="center",
                    fontsize=11, color="white", fontweight="bold")
            ax.text(0.10, y, GATE_LABELS.get(name, name), ha="left", va="center",
                    fontsize=9.5, color="#222222")
            y -= dy

    out = FIG / "phase4_fig1_validation_scorecard.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# Figure 2 — g(r): the amorphous fingerprint
# --------------------------------------------------------------------------- #
def fig2_gr(charac):
    cur = charac["static_glass"]["_curves"]
    ga = cur["g_all"]
    gc = cur["g_com"]
    xa, ma, sa = map(np.array, (ga["x"], ga["mean"], ga["sem"]))
    xc, mc, sc = map(np.array, (gc["x"], gc["mean"], gc["sem"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # -- all-atom g(r): intramolecular bonds + intermolecular structure
    ax1.plot(xa, ma, color=GREY, lw=1.4)
    ax1.fill_between(xa, ma - sa, ma + sa, color=GREY, alpha=0.3)
    ax1.axhline(1.0, ls="--", color="k", lw=0.8, alpha=0.6)
    ax1.axvspan(0, 1.7, color=BLUE, alpha=0.07)
    ax1.set_xlabel(r"$r$ (Angstrom)")
    ax1.set_ylabel(r"$g(r)$")
    ax1.set_title("g(r) atome-atome : liaisons internes + empilement")
    ax1.set_xlim(0, 7)
    ax1.annotate("pics intramoleculaires\n(liaisons C-H, C-C, C-O)",
                 xy=(1.0, 5.5), xytext=(2.1, 5.2), fontsize=9, color=BLUE,
                 arrowprops=dict(arrowstyle="->", color=BLUE))
    ax1.annotate("retour vers 1, ondulations larges\n= PAS d'ordre a longue distance = amorphe",
                 xy=(5.0, 1.0), xytext=(3.0, 2.6), fontsize=9, color=GREEN,
                 arrowprops=dict(arrowstyle="->", color=GREEN))

    # -- COM g(r): pure molecular packing
    good = mc > 0
    ax2.plot(xc, mc, color=BLUE, lw=1.4)
    ax2.fill_between(xc, np.maximum(mc - sc, 0), mc + sc, color=BLUE, alpha=0.25)
    ax2.axhline(1.0, ls="--", color="k", lw=0.8, alpha=0.6)
    ax2.set_xlabel(r"$r$ (Angstrom)")
    ax2.set_ylabel(r"$g_{\rm COM}(r)$")
    ax2.set_title("g(r) centre-de-masse : empilement moleculaire pur")
    ax2.set_xlim(0, 7)
    peak = charac["static_glass"]["rdf_com_first_peak_A"]
    ax2.axvline(peak, ls=":", color=RED, lw=1.2)
    ax2.annotate(f"1ere couche de coordination\nmoleculaire ~ {peak:.1f} A\n"
                 "(bruite : seulement 16 molecules)",
                 xy=(peak, 1.6), xytext=(1.2, 1.7), fontsize=9, color=RED,
                 arrowprops=dict(arrowstyle="->", color=RED))
    ax2.annotate("trou d'exclusion\n(rien de plus proche\nque ~4 A entre COM)",
                 xy=(2.0, 0.05), xytext=(2.2, 0.9), fontsize=9, color="#555555",
                 arrowprops=dict(arrowstyle="->", color="#555555"))

    fig.suptitle("Fig. 2 — La fonction g(r) : LA signature amorphe vs cristalline "
                 "(bande = ecart-type sur 8 verres)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = FIG / "phase4_fig2_gr_annotated.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# Figure 3 — S(q) and the finite-size blind spot
# --------------------------------------------------------------------------- #
def fig3_sq(charac):
    sq = charac["static_glass"]["_curves"]["sq"]
    x = np.array(sq["x"])
    m = np.array(sq["mean"], dtype=float)
    s = np.array(sq["sem"], dtype=float)
    qmin = sq["q_min"]
    principal = charac["static_glass"]["sq_principal_peak_A^-1"]

    trust = (x >= qmin) & np.isfinite(m)
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(x[trust], m[trust], "-o", ms=4, color=GREEN, label="S(q) fiable (q >= q_min)")
    ax.fill_between(x[trust], (m - s)[trust], (m + s)[trust], color=GREEN, alpha=0.25)

    # blind spot
    ax.axvspan(0, qmin, color=RED, alpha=0.12)
    ax.axvline(qmin, ls=":", color=RED, lw=1.4)
    ax.axhline(1.0, ls="--", color="k", lw=0.7, alpha=0.5)

    ymax = np.nanmax(m[trust]) * 1.15
    ax.set_ylim(0, ymax)
    ax.set_xlim(0, 8)
    # short vertical label INSIDE the thin blind-spot band
    ax.text(qmin / 2, ymax * 0.5, "ANGLE MORT  (q < q_min)", rotation=90,
            ha="center", va="center", fontsize=8.5, color=RED, fontweight="bold")
    # the longer explanation goes in the empty upper-right region
    ax.text(4.15, ymax * 0.92,
            "Sous q_min : aucun point de mesure possible dans une boite de ~15 A.\n"
            "La vit S(q->0) (structure a grande echelle), PAS le 1er pic de diffraction.\n"
            "Pour y acceder il faudrait une boite bien plus grande.",
            ha="left", va="top", fontsize=8.5, color=RED,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=RED, alpha=0.85))
    ax.annotate(f"q_min = 2*pi/L = {qmin:.2f} A^-1\n(boite ~15 A)",
                xy=(qmin, ymax * 0.12), xytext=(qmin + 0.6, ymax * 0.22),
                fontsize=9, color=RED, arrowprops=dict(arrowstyle="->", color=RED))
    ax.axvline(principal, ls="-.", color=ORANGE, lw=1.1)
    ax.annotate(f"pic principal obtenu ~ {principal:.2f} A^-1\n"
                "NON FIABLE : sous-echantillonne,\nnon pondere (exp. ~ 1.41)",
                xy=(principal, ymax * 0.85), xytext=(2.6, ymax * 0.9),
                fontsize=9, color=ORANGE, arrowprops=dict(arrowstyle="->", color=ORANGE))

    ax.set_xlabel(r"$q$ (Angstrom$^{-1}$)")
    ax.set_ylabel(r"$S(q)$")
    ax.set_title("Fig. 3 — Facteur de structure S(q) : ce que 'verrait' un diffractometre,\n"
                 "et pourquoi une petite boite a un angle mort a bas q", fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    out = FIG / "phase4_fig3_sq_finite_size.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# Figure 4 — Steinhardt q6: crystal vs glass discriminator
# --------------------------------------------------------------------------- #
def fig4_steinhardt(valid, charac):
    by = {g["name"]: g for g in valid["gates"]}
    fcc = by["Steinhardt: FCC positive control"]["values"]
    glass = by["Steinhardt: glass amorphous"]["values"]
    fcc_mean, fcc_std = fcc["q6_mean"], max(fcc["q6_std"], 0.004)  # widen spike for visibility
    gl_mean, gl_std = glass["q6_mean"], glass["q6_std"]

    x = np.linspace(0, 0.7, 600)

    def gauss(mu, sig):
        return np.exp(-0.5 * ((x - mu) / sig) ** 2) / (sig * np.sqrt(2 * np.pi))

    fig, ax = plt.subplots(figsize=(11, 6))
    yc = gauss(fcc_mean, fcc_std)
    yg = gauss(gl_mean, gl_std)
    ax.plot(x, yc, color=BLUE, lw=1.8)
    ax.fill_between(x, 0, yc, color=BLUE, alpha=0.25,
                    label=f"cristal FCC : q6 = {fcc_mean:.3f} (etroit, haut)")
    ax.plot(x, yg, color=RED, lw=1.8)
    ax.fill_between(x, 0, yg, color=RED, alpha=0.25,
                    label=f"verre sorbitol : q6 = {gl_mean:.2f} +/- {gl_std:.2f} (large, bas)")

    # classification threshold
    ax.axvline(0.40, ls="--", color="k", lw=1.0)
    ax.annotate("seuil de classement\nq6 >= 0.40 ET etroit\n=> 'ordonne' (cristal)",
                xy=(0.40, ax.get_ylim()[1] * 0.5), xytext=(0.46, ax.get_ylim()[1] * 0.55),
                fontsize=9, arrowprops=dict(arrowstyle="->", color="k"))
    ax.annotate("le verre echoue aux DEUX criteres\n(trop bas ET trop large) -> amorphe",
                xy=(gl_mean, gauss(gl_mean, gl_std).max() * 0.5),
                xytext=(0.02, ax.get_ylim()[1] * 0.7), fontsize=9, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED))

    ax.set_xlabel(r"$q_6$ (parametre d'ordre orientationnel de Steinhardt)")
    ax.set_ylabel("densite de probabilite (illustrative)")
    ax.set_title("Fig. 4 — q6 : le discriminateur cristal / verre.\n"
                 "Cristal = cages toutes identiques (pic etroit) ; verre = chaque cage "
                 "differente (large)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_yticks([])
    ax.text(0.5, -0.14, "Distributions dessinees a partir des moyenne +/- ecart-type MESURES "
            "(8 graines). Les 8 verres sont classes amorphes, sans exception.",
            transform=ax.transAxes, ha="center", fontsize=8.5, color="#555555")
    fig.tight_layout()
    out = FIG / "phase4_fig4_steinhardt_discriminator.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# Figure 5 — density: MACE over-densifies the glass
# --------------------------------------------------------------------------- #
def fig5_density(charac):
    dg = charac["static_glass"]
    mean, sem = dg["density_g_cm3"]
    per_glass_std = dg["density_per_glass_std_g_cm3"]

    fig, ax = plt.subplots(figsize=(9, 6))

    # expected relaxed-glass band: 2-4% below crystal
    lo, hi = CRYSTAL_RHO * 0.96, CRYSTAL_RHO * 0.98
    ax.axhspan(lo, hi, color=GREEN, alpha=0.18,
               label=f"verre relaxe ATTENDU : {lo:.3f}-{hi:.3f}\n(2-4 % sous le cristal)")
    ax.axhline(CRYSTAL_RHO, ls="--", color="k", lw=1.3, label=f"cristal (exp.) = {CRYSTAL_RHO:.2f}")

    # our result: mean with SEM error bar, and per-glass spread as a lighter band
    ax.errorbar([1], [mean], yerr=[sem], fmt="o", ms=12, color=RED, capsize=6,
                label=f"notre verre MACE = {mean:.3f} +/- {sem:.3f} (SEM)")
    ax.fill_between([0.7, 1.3], mean - per_glass_std, mean + per_glass_std,
                    color=RED, alpha=0.12,
                    label=f"dispersion entre graines +/- {per_glass_std:.3f} "
                          f"(~{100*per_glass_std/mean:.1f} %, taille finie)")

    ax.set_xlim(0.3, 2.4)
    ax.set_ylim(1.40, 1.52)
    ax.set_xticks([])
    ax.set_ylabel(r"densite (g/cm$^3$)")
    ax.set_title("Fig. 5 — MACE SUR-DENSIFIE le verre.\n"
                 "1.488 est AU NIVEAU du cristal, alors qu'un verre devrait etre en dessous.",
                 fontweight="bold")
    ax.annotate("biais a corriger / suivre\nen Phase 5 (controle #1)",
                xy=(1, mean), xytext=(1.5, 1.475), fontsize=9.5, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED))
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    out = FIG / "phase4_fig5_density_overdensification.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# Figure 6 — dynamics: why the glass is frozen
# --------------------------------------------------------------------------- #
def fig6_dynamics(charac):
    liq = charac["liquid_dynamics"]
    ser = liq["_series"]
    t_msd = np.array(ser["msd"]["lag_ps"])
    msd = np.array(ser["msd"]["msd_A2"])
    t_fs = np.array(ser["Fs"]["lag_ps"])
    fs = np.array(ser["Fs"]["Fs"])
    t_q = np.array(ser["Q"]["lag_ps"])
    Q = np.array(ser["Q"]["Q"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # -- MSD log-log with slope-1 guide
    ax1.loglog(t_msd, msd, "o-", ms=3, color=RED, label="MSD liquide 500 K")
    g = (t_msd > 0) & (msd > 0)
    ax1.loglog(t_msd[g], msd[g][0] * (t_msd[g] / t_msd[g][0]), "k--", lw=1,
               label="pente 1 = diffusion vraie")
    ax1.set_xlabel("temps (ps)")
    ax1.set_ylabel(r"MSD (Angstrom$^2$)")
    ax1.set_title("Deplacement des molecules : reste 'en cage'")
    ax1.legend(fontsize=9, loc="upper left")
    ax1.annotate(f"apres 3 ps : {msd[-1]:.2f} A^2\n(sqrt ~ 0.8 A << 6 A entre voisins)\n"
                 "=> molecule PIEGEE, D non mesurable",
                 xy=(t_msd[-1], msd[-1]), xytext=(0.05, 0.2),
                 fontsize=9, color=RED, arrowprops=dict(arrowstyle="->", color=RED))

    # -- correlators never cross 1/e
    ax2.plot(t_fs, fs, "-o", ms=3, color=PURPLE, label=f"Fs(q*, t) — auto-diffusion")
    ax2.plot(t_q, Q, "-s", ms=3, color=ORANGE, label="Q(t) — recouvrement structural")
    ax2.axhline(1 / np.e, ls="--", color="k", lw=0.9)
    ax2.text(0.1, 1 / np.e + 0.02, "seuil 1/e (relaxation atteinte EN-DESSOUS)",
             fontsize=8.5)
    ax2.set_ylim(0, 1.02)
    ax2.set_xlabel("temps (ps)")
    ax2.set_ylabel("correlation")
    ax2.set_title("Relaxation structurale (alpha) : JAMAIS atteinte")
    ax2.legend(fontsize=9, loc="lower left")
    ax2.annotate(f"les corr. plafonnent a\nFs~{fs[-1]:.2f}, Q~{Q[-1]:.2f}\n"
                 "loin de 1/e => tau_alpha\nNON mesurable dans 6 ps",
                 xy=(t_fs[-1], fs[-1]), xytext=(1.0, 0.55),
                 fontsize=9, color=PURPLE, arrowprops=dict(arrowstyle="->", color=PURPLE))

    fig.suptitle("Fig. 6 — Meme le LIQUIDE a 500 K est quasi-fige sur 6 ps. "
                 "Le VERRE a 150 K est totalement arrete -> dynamique inaccessible a la MD.",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = FIG / "phase4_fig6_dynamics_frozen.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# Figure 7 — capabilities map: what we can and cannot measure
# --------------------------------------------------------------------------- #
def fig7_capabilities(charac):
    dg = charac["static_glass"]
    eis = charac.get("e_is", {})
    rho = dg["density_g_cm3"][0]
    q6 = dg["q6_mean"][0]
    oo = dg["hbond_OO_distance_A"][0]
    e_is = eis.get("e_is_per_atom_mean_eV")

    can = [
        f"Structure statique : g(r), S(q) (q>=q_min)",
        f"Amorphe ? oui — q6 = {q6:.2f} (large), 8/8 verres",
        f"Densite = {rho:.3f} g/cm3 (biais connu : voir Fig. 5)",
        f"Geometrie H : O...O = {oo:.2f} A (= exp. 2.84)",
        f"Volume libre : Voronoi, cavites (relatif)",
        f"Energie du paysage : e_IS = {e_is:.1f} eV/atome" if e_is else
        "Energie du paysage : e_IS a ~1 meV/atome",
        "Thermo : saut dCp = 0.89 J/g/K",
    ]
    cannot = [
        "Coefficient d'auto-diffusion D",
        "Temps de relaxation alpha (tau_alpha)",
        "Tg 'dynamique' (tau = 100 s)",
        "Relaxation structurale du verre",
        "Viscosite, fragilite quantitative",
    ]

    fig, ax = plt.subplots(figsize=(13, 7.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.965, "Fig. 7 — Carte des capacites : MACE + cette machine (RTX 4080, 16 GB)",
            ha="center", fontsize=14, fontweight="bold")
    ax.text(0.5, 0.925, "La frontiere que la Phase 4 a etablie — et qui dicte la Phase 5",
            ha="center", fontsize=10.5, color="#444444")

    # left panel: CAN
    ax.add_patch(FancyBboxPatch((0.03, 0.14), 0.44, 0.72,
                 boxstyle="round,pad=0.01", linewidth=1.6,
                 edgecolor=GREEN, facecolor=GREEN, alpha=0.08))
    ax.text(0.25, 0.815, "✓  MESURABLE (fiable)", ha="center",
            fontsize=13, fontweight="bold", color=GREEN)
    ax.text(0.25, 0.775, "statique / thermodynamique — la ou MACE est valide",
            ha="center", fontsize=8.7, color="#3a6b3a", style="italic")
    yy = 0.72
    for item in can:
        ax.text(0.06, yy, "✓ " + item, ha="left", va="center", fontsize=10, color="#1a4d1a")
        yy -= 0.083

    # right panel: CANNOT
    ax.add_patch(FancyBboxPatch((0.53, 0.14), 0.44, 0.72,
                 boxstyle="round,pad=0.01", linewidth=1.6,
                 edgecolor=RED, facecolor=RED, alpha=0.07))
    ax.text(0.75, 0.815, "✗  HORS DE PORTEE", ha="center",
            fontsize=13, fontweight="bold", color=RED)
    ax.text(0.75, 0.775, "dynamique : temps de relaxation >> fenetre MD (ns << s)",
            ha="center", fontsize=8.7, color="#7a2a2a", style="italic")
    yy = 0.72
    for item in cannot:
        ax.text(0.56, yy, "✗ " + item, ha="left", va="center", fontsize=10, color="#6b1a1a")
        yy -= 0.083

    # bottom banner
    ax.add_patch(FancyBboxPatch((0.03, 0.02), 0.94, 0.085,
                 boxstyle="round,pad=0.008", linewidth=0,
                 facecolor="#1f77b4", alpha=0.12))
    ax.text(0.5, 0.062, "=>  Phase 5 (pression) visera des OBSERVABLES STATIQUES "
            "(densite, g(r), volume libre, q6, e_IS) avant/apres pression — pas la dynamique.",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#134a70")

    out = FIG / "phase4_fig7_capabilities_map.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
def main() -> int:
    FIG.mkdir(exist_ok=True)
    valid, charac = load()
    outs = [
        fig1_scorecard(valid),
        fig2_gr(charac),
        fig3_sq(charac),
        fig4_steinhardt(valid, charac),
        fig5_density(charac),
        fig6_dynamics(charac),
        fig7_capabilities(charac),
    ]
    print("Phase 4 explanatory figures written:")
    for o in outs:
        print(f"  -> {o.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
