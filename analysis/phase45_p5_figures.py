"""Figures pédagogiques P4.5 + P5 — auto-documentées, JSON-only (aucun MACE, aucun GPU).

But
---
Générer un petit jeu de schémas explicatifs pour comprendre :
  * Phase 4.5 — « bonne raideur, mauvais volume » (le rayon de coupure 5 A) ;
  * Phase 5   — le protocole de fork apparié (seule l'histoire de pression diffère) ;
  * Phase 5   — « plus dense mais pas plus profond » (le paysage d'énergie).

Choix de conception (comme analysis/phase4_figures.py) : ce script ne dépend QUE de
``json`` + ``numpy`` + ``matplotlib``. Pas de MACE, pas de torch, pas de GPU — donc il
peut tourner sans rien perturber, même pendant un run de production sur le GPU.

Entrées (fichiers de résultats déjà committés) :
    runs/phase4p5/eos_permit.json   (courbe E-V / P-V du paracétamol, 5 A)
    runs/phase4p5/sorbitol_v0.json  (biais de volume sur le vrai sorbitol)

Sorties (figures/) :
    phase45_fig1_raideur_volume.png    -- E(V) : même courbure, minimum décalé
    phase5_fig2_protocole_fork.png     -- P(t)/T(t) des deux branches
    phase5_fig3_dense_pas_profond.png  -- schéma paysage : mécanique vs relaxation

Lancer (racine du repo, env `md`) :
    python analysis/phase45_p5_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
EOS = ROOT / "runs/phase4p5/eos_permit.json"
SORB = ROOT / "runs/phase4p5/sorbitol_v0.json"

EV_A3_TO_GPA = 160.21766208
BLUE = "#1f77b4"
RED = "#d62728"
GREEN = "#2ca02c"
ORANGE = "#ff7f0e"
GREY = "#7f7f7f"
PURPLE = "#9467bd"


# --- modèle Birch-Murnaghan (numpy pur, recopié pour rester autonome) --------- #
def bm_energy(V, E0, V0, B0_GPa, B0p):
    V = np.asarray(V, float)
    B0 = B0_GPa / EV_A3_TO_GPA
    eta = (V0 / V) ** (2.0 / 3.0)
    return E0 + (9.0 * V0 * B0 / 16.0) * (
        (eta - 1.0) ** 3 * B0p + (eta - 1.0) ** 2 * (6.0 - 4.0 * eta))


def bm_pressure(V, V0, B0_GPa, B0p):
    V = np.asarray(V, float)
    B0 = B0_GPa / EV_A3_TO_GPA
    eta = (V0 / V) ** (2.0 / 3.0)
    return 1.5 * B0 * (eta ** 3.5 - eta ** 2.5) * (
        1.0 + 0.75 * (B0p - 4.0) * (eta - 1.0)) * EV_A3_TO_GPA


# --------------------------------------------------------------------------- #
# Figure 1 — P4.5 : même raideur (B0), minimum décalé (V0) = sur-densification
# --------------------------------------------------------------------------- #
def fig1_raideur_volume():
    res = json.loads(EOS.read_text(encoding="utf-8"))
    sorb = json.loads(SORB.read_text(encoding="utf-8"))
    n_cells = res["n_cells"]
    bm = res["fit_birch_murnaghan"]
    B0 = bm["B0_GPa"]
    B0p = bm["B0_prime"]
    E0 = bm["E0_eV"]
    V0_mace_tot = bm["V0_A3"]
    V0_mace_cell = V0_mace_tot / n_cells
    V0_exp_cell = 759.1                         # maille expérimentale basse-T (CIF)
    V0_exp_tot = V0_exp_cell * n_cells

    rows = sorted(res["curve"], key=lambda r: r["V_A3"])
    Vd = np.array([r["V_A3"] for r in rows])
    Ed = np.array([r["E_eV"] for r in rows])
    Pd = np.array([r["P_GPa"] for r in rows])

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(15, 6))

    # -- Panneau A : deux puits d'énergie, MÊME forme, minimum décalé ---------- #
    Vg_cell = np.linspace(590, 800, 400)
    Vg_tot = Vg_cell * n_cells
    E_mace = bm_energy(Vg_tot, E0, V0_mace_tot, B0, B0p) - E0            # min a 0
    E_exp = bm_energy(Vg_tot, E0, V0_exp_tot, B0, B0p) - E0             # meme raideur, V0 exp.

    axA.plot(Vg_cell, E_exp, color=GREEN, lw=2.2,
             label=f"si le minimum etait au bon endroit\n(V0 exp. = {V0_exp_cell:.0f} A^3, meme raideur)")
    axA.plot(Vg_cell, E_mace, color=RED, lw=2.2,
             label=f"MACE 5 A (V0 = {V0_mace_cell:.0f} A^3)")
    axA.plot(Vd / n_cells, Ed - E0, "o", color=RED, ms=6, zorder=5,
             label="points calcules MACE")
    axA.axvline(V0_mace_cell, ls=":", color=RED, lw=1.2)
    axA.axvline(V0_exp_cell, ls=":", color=GREEN, lw=1.2)

    # fleche du decalage de volume
    ymid = 0.9
    axA.annotate("", xy=(V0_mace_cell, ymid), xytext=(V0_exp_cell, ymid),
                 arrowprops=dict(arrowstyle="<->", color="k", lw=1.6))
    axA.text((V0_mace_cell + V0_exp_cell) / 2, ymid + 0.12,
             "-7,2 %\n(trop dense)", ha="center", va="bottom",
             fontsize=11, fontweight="bold")
    axA.text(V0_mace_cell, -0.28, "minimum MACE\n(volume trop petit)",
             ha="center", va="top", fontsize=9, color=RED)
    axA.text(V0_exp_cell, -0.28, "minimum reel\n(experience)",
             ha="center", va="top", fontsize=9, color=GREEN)

    axA.set_ylim(-0.55, 2.6)
    axA.set_xlim(600, 795)
    axA.set_xlabel("volume par maille (A^3)  --  <- plus dense | plus dilate ->")
    axA.set_ylabel("energie relative au minimum (eV)")
    axA.set_title("A. Meme COURBURE (raideur B0), minimum DECALE", fontweight="bold")
    axA.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    axA.text(0.02, 0.97,
             "La 'largeur' du puits = la raideur B0.\n"
             "Les deux puits ont la MEME largeur\n"
             "=> B0 correct. Ils sont juste centres\n"
             "a des volumes differents => V0 faux.",
             transform=axA.transAxes, ha="left", va="top", fontsize=8.5,
             bbox=dict(boxstyle="round,pad=0.4", fc="#fffbe6", ec="#e0c060"))

    # -- Panneau B : P vs volume REDUIT V/V0 -> les courbes se superposent ----- #
    x_data = Vd / V0_mace_tot
    xg = np.linspace(0.855, 1.06, 300)
    P_ref = bm_pressure(xg, 1.0, 11.6, 7.0)           # reference litterature (B0=11.6)

    axB.axhline(0, color="k", lw=0.6)
    axB.plot(xg, P_ref, "--", color=GREEN, lw=2.0,
             label="reference litterature (B0 = 11,6 GPa)")
    axB.plot(x_data, Pd, "o-", color=RED, ms=6, lw=1.4,
             label="MACE (ramene a son propre V0)")
    axB.axvline(1.0, ls=":", color=GREY, lw=1.0)
    axB.set_xlabel("volume reduit  V / V0  (chaque courbe sur SON propre V0)")
    axB.set_ylabel("pression (GPa)")
    axB.set_title("B. En deformation REDUITE, la reponse en pression se superpose",
                  fontweight="bold")
    axB.legend(loc="upper right", fontsize=9)
    axB.text(0.02, 0.03,
             "C'est exactement l'astuce de la Phase 5 :\n"
             "on ne parle jamais de volume absolu,\n"
             "mais de V/V0 (deformation reduite)\n"
             "=> le biais de V0 s'annule, B0 (valide) pilote.",
             transform=axB.transAxes, ha="left", va="bottom", fontsize=8.5,
             bbox=dict(boxstyle="round,pad=0.4", fc="#eef6ff", ec=BLUE))

    dv_sorb = sorb["dV_vs_RT_pct"]
    fig.suptitle("Phase 4.5 -- le 'permis de pression' : MACE 5 A a la BONNE RAIDEUR mais un VOLUME trop petit.\n"
                 f"Paracetamol : V0 -7,2 %  |  vrai sorbitol : {dv_sorb:+.1f} % (dont ~2-4 % thermique -> biais MACE doux)",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = FIG / "phase4" / "phase45_fig1_raideur_volume.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# Figure 2 — P5 : protocole de fork (P(t) et T(t) des deux branches)
# --------------------------------------------------------------------------- #
def fig2_protocole_fork():
    # timeline (ps) d'apres le pre-enregistrement (durees de production)
    t_fork = 20.0
    compress, hold, decompress, reequil = 10.0, 50.0, 10.0, 20.0
    cool, sample = 15.0, 25.0
    t_treat_end = t_fork + compress + hold + decompress + reequil   # 110
    t_cool_end = t_treat_end + cool                                 # 125
    t_end = t_cool_end + sample                                     # 150
    P_hi = 0.8

    fig, (axP, axT) = plt.subplots(2, 1, figsize=(13, 8), sharex=True,
                                   gridspec_kw={"height_ratios": [1.25, 1]})

    # ---- P(t) ----
    # traité
    tt = [0, t_fork, t_fork + compress, t_fork + compress + hold,
          t_fork + compress + hold + decompress, t_treat_end, t_cool_end, t_end]
    pp = [0, 0, P_hi, P_hi, 0, 0, 0, 0]
    axP.plot(tt, pp, color=RED, lw=2.6, label="branche TRAITEE")
    axP.plot([0, t_end], [0, 0], color=BLUE, lw=2.6, ls=(0, (6, 4)),
             label="branche REFERENCE (reste a P=0)")
    axP.fill_between([t_fork + compress, t_fork + compress + hold], 0, P_hi,
                     color=RED, alpha=0.10)

    axP.axvline(t_fork, color="k", lw=1.3, ls="-")
    axP.text(t_fork, P_hi * 1.02, "FORK UNIQUE\n(copie identique :\nmemes positions ET vitesses)",
             ha="center", va="bottom", fontsize=9, fontweight="bold")
    # etiquettes d'etapes (traité)
    def stage(x0, x1, y, txt, col):
        axP.annotate("", xy=(x1, y), xytext=(x0, y),
                     arrowprops=dict(arrowstyle="<->", color=col, lw=1.1))
        axP.text((x0 + x1) / 2, y + 0.03, txt, ha="center", va="bottom",
                 fontsize=8.2, color=col)
    stage(t_fork, t_fork + compress, 0.40, "compression\n(rampe)", RED)
    stage(t_fork + compress, t_fork + compress + hold, 0.83, "MAINTIEN 50 ps\n(fenetre plastique)", RED)
    stage(t_fork + compress + hold, t_treat_end - reequil, 0.40, "decompr.\n(rampe)", RED)
    stage(t_treat_end - reequil, t_treat_end, 0.12, "reequilibre\nP=0", RED)

    axP.axvspan(t_treat_end, t_cool_end, color=PURPLE, alpha=0.10)
    axP.axvspan(t_cool_end, t_end, color=GREEN, alpha=0.10)
    axP.set_ylim(-0.08, 1.15)
    axP.set_ylabel("pression (GPa)")
    axP.set_title("Phase 5 -- protocole de fork apparie : SEULE l'histoire de pression differe entre les deux branches",
                  fontweight="bold", fontsize=12)
    axP.legend(loc="center right", fontsize=9.5)

    # ---- T(t) ---- (identique pour les deux branches)
    T_low, T_hold = 150.0, 350.0
    tT = [0, t_fork, t_treat_end, t_cool_end, t_end]
    TT = [T_low, T_hold, T_hold, T_low, T_low]
    axT.plot(tT, TT, color="k", lw=2.6, label="TEMPERATURE (identique aux 2 branches)")
    axT.axhline(T_hold, ls=":", color=GREY, lw=1.0)
    axT.text(t_fork + 3, T_hold + 6, "T_hold = 350 K  (juste SOUS le Tg apparent en MD)",
             fontsize=9, color="#333333")
    axT.axvspan(t_treat_end, t_cool_end, color=PURPLE, alpha=0.10)
    axT.axvspan(t_cool_end, t_end, color=GREEN, alpha=0.10)
    axT.text((t_treat_end + t_cool_end) / 2, 250, "refroidit\nles DEUX\npareil",
             ha="center", fontsize=8.5, color=PURPLE)
    axT.text((t_cool_end + t_end) / 2, 250, "echantillonne\na 150 K\n(9 snapshots)",
             ha="center", fontsize=8.5, color="#2a7a2a")
    axT.set_ylim(120, 400)
    axT.set_xlim(0, t_end)
    axT.set_xlabel("temps de simulation (ps)")
    axT.set_ylabel("temperature (K)")
    axT.legend(loc="lower left", fontsize=9)

    fig.text(0.5, 0.028,
             "Les deux branches subissent le MEME nombre de pas MD, la meme temperature, le meme refroidissement.",
             ha="center", fontsize=9, style="italic", color="#333333")
    fig.text(0.5, 0.006,
             "Tout nombre rapporte = difference appariee (traite - reference) => les biais communs "
             "(taille finie, sur-densification MACE) s'annulent.",
             ha="center", fontsize=9, style="italic", color="#333333")
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    out = FIG / "phase5" / "phase5_fig2_protocole_fork.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# Figure 3 — P5 : « plus dense mais pas plus profond » (schema du paysage)
# --------------------------------------------------------------------------- #
def fig3_dense_pas_profond():
    # paysage d'energie schematique (rugueux) : E(x), x = coordonnee de configuration
    x = np.linspace(0, 10, 800)
    E = 0.045 * (x - 5.2) ** 2 + 0.45 * np.cos(1.9 * x) + 0.18 * np.cos(4.3 * x + 1.0)

    fig, ax = plt.subplots(figsize=(12, 6.4))
    ax.plot(x, E, color=GREY, lw=2.4)
    ax.fill_between(x, E, E.max() + 0.3, color="#f4f4f4", zorder=0)

    # points remarquables (choisis pour le schema)
    x_ref = 5.55
    x_treat = 3.35            # plus dense = plus a gauche (mur repulsif)
    x_deep = 6.75             # un bassin plus profond, NON atteint
    def Ey(xi):
        return float(np.interp(xi, x, E))

    ax.plot(x_ref, Ey(x_ref), "o", color=BLUE, ms=15, zorder=6)
    ax.text(x_ref, Ey(x_ref) - 0.32, "REFERENCE\n(verre non traite)", ha="center",
            va="top", fontsize=9.5, color=BLUE, fontweight="bold")

    ax.plot(x_treat, Ey(x_treat), "o", color=RED, ms=15, zorder=6)
    ax.text(1.75, Ey(x_treat) + 0.62, "TRAITE\nplus dense, e_IS un peu\nPLUS HAUTE (+0,55 meV/atome,\ndans le bruit)",
            ha="center", va="bottom", fontsize=9, color=RED, fontweight="bold")

    # fleche observee : ref -> treated (mecanique)
    ax.add_patch(FancyArrowPatch((x_ref, Ey(x_ref)), (x_treat, Ey(x_treat)),
                 connectionstyle="arc3,rad=0.25", arrowstyle="-|>",
                 mutation_scale=22, lw=2.4, color=RED, zorder=5))
    ax.text(4.75, Ey(x_ref) + 1.05, "ce qu'on OBSERVE :\npression = pousse sur le mur repulsif\n(plus dense, pas plus bas) = MECANIQUE",
            ha="center", fontsize=9, color=RED,
            bbox=dict(boxstyle="round,pad=0.35", fc="#fdecec", ec=RED))

    # fleche desiree : ref -> deeper basin (relaxation, NON observee)
    ax.plot(x_deep, Ey(x_deep), "o", color=GREEN, ms=13, zorder=6, alpha=0.5)
    ax.add_patch(FancyArrowPatch((x_ref, Ey(x_ref)), (x_deep, Ey(x_deep)),
                 connectionstyle="arc3,rad=-0.25", arrowstyle="-|>",
                 mutation_scale=22, lw=2.4, color=GREEN, ls=(0, (5, 3)), zorder=5))
    ax.text(7.4, Ey(x_deep) - 0.05, "ce que serait une VRAIE relaxation :\nbassin plus PROFOND (e_IS plus basse)\na densite egale -- NON observe (aux echelles MD accessibles)",
            ha="left", va="center", fontsize=9, color="#1f6b1f",
            bbox=dict(boxstyle="round,pad=0.35", fc="#eaf6ea", ec=GREEN))

    ax.annotate("", xy=(0.6, E.max() - 0.1), xytext=(0.6, E.min() + 0.1),
                arrowprops=dict(arrowstyle="->", color="k", lw=1.3))
    ax.text(0.35, (E.max() + E.min()) / 2, "energie e_IS (profondeur du bassin)",
            rotation=90, va="center", ha="right", fontsize=9)
    ax.annotate("plus dense", xy=(1.2, E.max() + 0.05), fontsize=9, color="#555")
    ax.annotate("plus dilate", xy=(8.2, E.max() + 0.05), fontsize=9, color="#555")

    ax.set_xlim(0, 10)
    ax.set_ylim(E.min() - 0.7, E.max() + 0.6)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Phase 5 -- le resultat du smoke-test : « PLUS DENSE MAIS PAS PLUS PROFOND »\n"
                 "(schema du paysage d'energie ; c'est ce que la sonde a maintien long re-teste maintenant)",
                 fontweight="bold", fontsize=12)
    fig.tight_layout()
    out = FIG / "phase5" / "phase5_fig3_dense_pas_profond.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def main() -> int:
    FIG.mkdir(exist_ok=True)
    outs = [fig1_raideur_volume(), fig2_protocole_fork(), fig3_dense_pas_profond()]
    print("Figures P4.5 + P5 ecrites :")
    for o in outs:
        print(f"  -> {o.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
