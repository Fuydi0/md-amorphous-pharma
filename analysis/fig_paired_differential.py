"""Q3b — Why a biased potential still yields defensible conclusions: the paired same-seed trick.

Two didactic panels:
  LEFT  — absolute values across independent seeds: the ±95 K scatter (real data) makes any
          single-run absolute number uninterpretable.
  RIGHT — the same-seed fork: reference and treated share the SAME seed, so the common MACE bias
          (over-densification) cancels in the difference, and a small clean Δ survives
          (Δρ +1.66 % retained, Δe_IS −2.0 meV/atom deepening).

Reads the seed-scatter JSON for the left panel; the right panel is a labelled schematic using
the project's real Phase-5 numbers.

Output: figures/synthese/paired_differential_explainer.png
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

with open("runs/phase3e/sorbitol_seed_scatter.json", encoding="utf-8") as f:
    SC = json.load(f)
vals = [s["tg_energy_K"] for s in SC["per_seed"]]
mean, std = SC["tg_energy_stats"]["mean"], SC["tg_energy_stats"]["std"]

fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 6.0))

# ---- LEFT: absolute values are hopeless ----
x = np.arange(1, len(vals) + 1)
axL.axhspan(mean - std, mean + std, color="#f0a500", alpha=0.16)
axL.axhline(mean, color="#f0a500", ls=":", lw=1.2)
axL.scatter(x, vals, s=90, color="#c0392b", zorder=5)
axL.set_xlim(0.3, len(vals) + 0.7)
axL.set_ylim(150, 520)
axL.set_xlabel("trempe indépendante (n° de seed)")
axL.set_ylabel("Tg absolu mesuré (K)")
axL.set_title("Valeur ABSOLUE, seeds indépendants\n→ ininterprétable", fontsize=12, color="#c0392b")
axL.text(0.6, mean + std + 8, f"±{std:.0f} K : un run isolé atterrit\nn'importe où dans 200–480 K",
         fontsize=9.5, color="#a06f00", weight="bold")
axL.grid(alpha=0.15)

# ---- RIGHT: paired same-seed fork cancels the common bias ----
axR.axis("off")
axR.set_xlim(0, 1); axR.set_ylim(0, 1)
axR.set_title("Différence APPARIÉE, même seed\n→ le biais commun s'annule", fontsize=12, color="#1f8b4c")

# fork point
axR.plot(0.14, 0.72, "o", ms=12, color="#333")
axR.text(0.14, 0.80, "fork unique\n(mêmes positions + vitesses)", ha="center", fontsize=9)
# two branches
axR.annotate("", xy=(0.42, 0.86), xytext=(0.16, 0.73), arrowprops=dict(arrowstyle="->", color="#1f5fbf", lw=2))
axR.annotate("", xy=(0.42, 0.58), xytext=(0.16, 0.71), arrowprops=dict(arrowstyle="->", color="#c0392b", lw=2))
axR.text(0.45, 0.86, "RÉFÉRENCE — reste à P=0", color="#1f5fbf", fontsize=10, va="center", weight="bold")
axR.text(0.45, 0.58, "TRAITÉE — comprime / maintient / décomprime", color="#c0392b", fontsize=10, va="center", weight="bold")

# common bias band
axR.add_patch(plt.Rectangle((0.06, 0.30), 0.88, 0.12, facecolor="#f0a500", alpha=0.18, edgecolor="#c99a1e"))
axR.text(0.5, 0.36, "biais MACE commun (sur-densification ~7 %, bruit de taille finie)",
         ha="center", fontsize=9.5, color="#8a6d1a", style="italic")
axR.annotate("", xy=(0.5, 0.30), xytext=(0.5, 0.24), arrowprops=dict(arrowstyle="->", color="#333"))
axR.text(0.5, 0.225, "on prend la DIFFÉRENCE traité − référence (même seed)", ha="center", fontsize=9.5)

# clean surviving delta
axR.add_patch(plt.Rectangle((0.20, 0.05), 0.60, 0.12, facecolor="#eaf7ef", edgecolor="#1f8b4c", lw=1.6))
axR.text(0.5, 0.11, "Δ propre qui SURVIT :  Δρ retenu +1,66 %   ·   Δe_IS −2,0 meV/atome",
         ha="center", fontsize=10.5, color="#1f8b4c", weight="bold")

fig.suptitle("Pourquoi un potentiel biaisé donne quand même des conclusions défendables : le différentiel apparié",
             fontsize=13, weight="bold", y=1.0)
fig.savefig("figures/synthese/paired_differential_explainer.png", dpi=150, bbox_inches="tight", facecolor="white")
print("wrote figures/synthese/paired_differential_explainer.png")
