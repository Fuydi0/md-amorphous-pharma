"""Q1 — The "capability frontier": the project's North Star as one designed figure.

Draws the hard boundary between what MD-MLIP on this workstation measures reliably
(static / energetic / paired-differential observables) and what is out of reach (absolute
slow dynamics, behind the ~15-decade relaxation wall). Each observable is tagged with the
hypothesis that pinned it. This is a *designed* schematic; the numbers are the project's
real, cited values.

Output: figures/synthese/capability_frontier.png
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

GREEN, RED, INK, MUTED = "#1f8b4c", "#c0392b", "#1b1f27", "#5b6472"
GREEN_BG, RED_BG = "#eaf7ef", "#fdeceb"

TRUST = [
    ("Module de compressibilité B₀", "11,6 GPa — pile sur la référence", "H14"),
    ("Énergie du paysage e_IS", "Δ apparié (approfondissement −2,0 meV/at.)", "H21"),
    ("Structure — RDF g(r) / S(q)", "amorphe confirmé, 8/8", "H17"),
    ("Thermodynamique — ΔCp", "0,89 J/g/K = expérience", "H12"),
    ("Densité en déformation réduite", "Δρ retenu +1,66 %", "H15·H20"),
    ("Géométrie moléculaire", "liaisons à ±0,017 Å", "H2"),
]
OUT_OF_REACH = [
    ("Tg absolu", "±95 K de bruit (1 seed / 416 at.)", "H8·H9"),
    ("τα — temps de relaxation α", "ne franchit jamais 1/e en 6 ps", "H18"),
    ("Coefficient de diffusion D", "pas de régime diffusif", "H18"),
    ("Fragilité / VFT extrapolé", "270 K expt non épinglé", "H8"),
    ("Vieillissement lent du verre", "mur des ~15 décades", "H11"),
]


def draw_chip(ax, x, y, w, h, title, val, tag, edge, bg):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                linewidth=1.2, edgecolor=edge, facecolor=bg, mutation_aspect=1))
    ax.text(x + 0.014, y + h - 0.028, title, fontsize=10.5, weight="bold", color=INK, va="top")
    ax.text(x + 0.014, y + 0.016, val, fontsize=9, color=MUTED, va="bottom")
    ax.text(x + w - 0.014, y + h - 0.022, tag, fontsize=8.5, weight="bold", color=edge,
            va="top", ha="right")


def main():
    fig, ax = plt.subplots(figsize=(12, 7.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    fig.suptitle("Frontière de capacité — ce que la MD-MLIP sur cette station peut et ne peut pas mesurer",
                 fontsize=14.5, weight="bold", y=0.975)
    ax.text(0.5, 0.92,
            "MACE-OFF, sorbitol 416 atomes, RTX 4080.  Règle : ne revendiquer que du statique/énergétique "
            "ou des différences appariées ; jamais de dynamique lente absolue.",
            ha="center", fontsize=9.5, color=MUTED)

    # column headers
    ax.add_patch(FancyBboxPatch((0.03, 0.80), 0.44, 0.055, boxstyle="round,pad=0.004,rounding_size=0.01",
                                facecolor=GREEN, edgecolor="none"))
    ax.text(0.25, 0.827, "FIABLE  —  statique · énergétique · Δ apparié",
            ha="center", va="center", color="white", weight="bold", fontsize=10)
    ax.add_patch(FancyBboxPatch((0.53, 0.80), 0.44, 0.055, boxstyle="round,pad=0.004,rounding_size=0.01",
                                facecolor=RED, edgecolor="none"))
    ax.text(0.75, 0.827, "HORS DE PORTÉE  —  dynamique lente absolue",
            ha="center", va="center", color="white", weight="bold", fontsize=10.5)

    ch, gap = 0.098, 0.016
    y = 0.80 - 0.02
    for i, (t, v, tag) in enumerate(TRUST):
        yy = y - (i + 1) * (ch + gap)
        draw_chip(ax, 0.03, yy, 0.44, ch, t, v, tag, GREEN, GREEN_BG)
    for i, (t, v, tag) in enumerate(OUT_OF_REACH):
        yy = y - (i + 1) * (ch + gap)
        draw_chip(ax, 0.53, yy, 0.44, ch, t, v, tag, RED, RED_BG)

    # decade ruler at the bottom
    ry, rx0, rx1 = 0.055, 0.06, 0.94
    ax.plot([rx0, rx1], [ry, ry], color=INK, lw=2, zorder=1)
    decades = list(range(-15, 3))  # 10^-15 s ... 10^2 s
    def xof(d):
        return rx0 + (rx1 - rx0) * (d - decades[0]) / (decades[-1] - decades[0])
    for d in decades:
        ax.plot([xof(d), xof(d)], [ry - 0.008, ry + 0.008], color=INK, lw=1)
    # MD window ~ 1e-13 .. 1e-8 s
    ax.add_patch(plt.Rectangle((xof(-13), ry - 0.02), xof(-8) - xof(-13), 0.04,
                               facecolor=GREEN, alpha=0.25, edgecolor=GREEN, lw=1.2))
    ax.text((xof(-13) + xof(-8)) / 2, ry + 0.035, "fenêtre MD  (~5 décades)",
            ha="center", fontsize=9, color=GREEN, weight="bold")
    ax.annotate("Tg expérimental\nτα = 100 s", xy=(xof(2), ry), xytext=(xof(2) - 0.02, ry + 0.05),
                ha="center", fontsize=9, color=RED, weight="bold",
                arrowprops=dict(arrowstyle="->", color=RED))
    ax.text(0.5, ry - 0.045,
            "Le Tg expérimental est ~10 décades au-delà de la fenêtre MD (mur des ~15 décades, Berthier & Ediger 2022).",
            ha="center", fontsize=9, color=MUTED)
    ax.text(rx0, ry + 0.02, "10⁻¹⁵ s", fontsize=8, color=MUTED, ha="left")
    ax.text(rx1, ry + 0.02, "10² s", fontsize=8, color=MUTED, ha="right")

    fig.savefig("figures/synthese/capability_frontier.png", dpi=150, bbox_inches="tight", facecolor="white")
    print("wrote figures/synthese/capability_frontier.png")


if __name__ == "__main__":
    main()
