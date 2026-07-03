"""Q5 — Phase-5 mechanism in one plot: "dense first (mechanical), deep later (real aging)".

Twin-axis time series across the pressure-hold checkpoints (0/50/100/150/200 ps at 0.8 GPa):
the density jumps immediately then recedes, while the inherent-structure energy e_IS only
deepens after ~100 ps — the literal separation of timescales, and the nuanced H21 verdict.
Reads runs/phase5/probe_seed1001_p0.8GPa.json directly.

Output: figures/phase5/phase5_eis_dose_response.png
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("runs/phase5/probe_seed1001_p0.8GPa.json", encoding="utf-8") as f:
    P = json.load(f)

curve = P["curve"]
t = [c["t_hold_ps"] for c in curve]
d_eis = [c["delta_e_is_meV"] for c in curve]
excess = [c["excess_meV"] for c in curve]
rho = [cp["density_g_cm3"][0] for cp in P["per_checkpoint"]]  # density under 0.8 GPa

fig, axL = plt.subplots(figsize=(9.4, 6.0))
axR = axL.twinx()

# right axis: density (mechanical, immediate)
lr, = axR.plot(t, rho, "o-", color="#2e8b57", lw=2, ms=7, label="densité sous 0,8 GPa (mécanique)")
axR.set_ylabel("densité sous pression  (g/cm³)", color="#2e8b57")
axR.tick_params(axis="y", labelcolor="#2e8b57")
axR.set_ylim(1.528, 1.572)

# left axis: e_IS deepening (raw + density-corrected excess)
l1, = axL.plot(t, d_eis, "o-", color="#1f5fbf", lw=2.2, ms=7, label="Δe_IS brut")
l2, = axL.plot(t, excess, "s--", color="#c0392b", lw=2.2, ms=7,
               label="excès densité-corrigé (Contrôle n°2)")
axL.set_ylabel("Δe_IS  (meV/atome)  — plus bas = plus profond", color="#1f2937")
axL.set_xlabel("temps de maintien sous 0,8 GPa  (ps)")
axL.axhline(0, color="#999", lw=0.8)
axL.set_ylim(-2.8, 0.5)

# annotations telling the story
axR.annotate("densité : saute tout de suite (+2 %),\npuis redescend → mécanique",
             xy=(50, rho[1]), xytext=(70, 1.5695), fontsize=9, color="#2e8b57",
             arrowprops=dict(arrowstyle="->", color="#2e8b57"))
axL.annotate("e_IS : s'approfondit plus tard,\nsature vers ~100–150 ps",
             xy=(150, d_eis[3]), xytext=(78, -2.65), fontsize=9, color="#1f5fbf",
             arrowprops=dict(arrowstyle="->", color="#1f5fbf"))
axL.text(102, -1.15, "l'excès survit (~86 %)\n→ vrai vieillissement,\npas densification",
         fontsize=9, color="#c0392b", weight="bold")

lines = [l1, l2, lr]
axL.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=9, framealpha=0.95)
axL.set_title("Phase 5 — « plus dense d'abord (mécanique), plus profond ensuite (relaxation) »\n"
              "e_IS et densité se découplent sous pression (H21, nuancée)", fontsize=12)
axL.grid(alpha=0.15)

fig.savefig("figures/phase5/phase5_eis_dose_response.png", dpi=150, bbox_inches="tight", facecolor="white")
print("wrote figures/phase5/phase5_eis_dose_response.png")
