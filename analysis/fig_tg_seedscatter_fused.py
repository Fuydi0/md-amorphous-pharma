"""Q2 — The flagship honest failure in one panel: Tg-vs-cooling-rate AND why it is refuted.

Overlays the reliable-subset rate trend (energy-Tg for 20/10/5 K/ps + linear and VFT fits,
extrapolated to the experimental rate) with the Phase-3e 8-seed cloud, drawn as a ±95 K band
that visibly *swallows* the ~50 K/decade slope. Reads the real JSON — nothing is hardcoded.

Output: figures/synthese/tg_rate_seedscatter_fused.png
"""
from __future__ import annotations

import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

with open("runs/phase3c/sorbitol_tg_extrapolation.json", encoding="utf-8") as f:
    TG = json.load(f)
with open("runs/phase3e/sorbitol_seed_scatter.json", encoding="utf-8") as f:
    SC = json.load(f)

reliable = [r for r in TG["per_rate"] if not r["under_equilibrated"]]
ae = TG["analysis_energy"]
lin, vft = ae["linear_fit"], ae["vft_fit"]
rate_exp = TG["rate_exp_K_per_ps"]
tg_exp = TG["tg_exp_K"]
seed_mean = SC["tg_energy_stats"]["mean"]
seed_std = SC["tg_energy_stats"]["std"]
seed_vals = [s["tg_energy_K"] for s in SC["per_seed"]]


def vft_curve(q):
    return vft["T0_K"] + vft["B_K"] / (vft["lnK"] - math.log(q))


fig, ax = plt.subplots(figsize=(9.6, 6.4))

# ±95 K noise band (single-quench dispersion) spanning the whole axis — the point of the figure
ax.axhspan(seed_mean - seed_std, seed_mean + seed_std, color="#f0a500", alpha=0.15, zorder=0)
ax.axhline(seed_mean, color="#f0a500", lw=1, ls=":", zorder=1)
ax.text(-12.6, seed_mean + seed_std - 6,
        f"dispersion d'un run unique : {seed_mean:.0f} ± {seed_std:.0f} K (±1σ, 8 seeds)",
        color="#a06f00", fontsize=9.5, weight="bold", va="top")

# experimental Tg
ax.axhline(tg_exp, color="#2e8b57", lw=1.6, ls="-.")
ax.text(-12.6, tg_exp - 4, f"Tg expérimental = {tg_exp:.0f} K", color="#2e8b57",
        fontsize=9.5, weight="bold", va="top")

# reliable-subset points
xs = [math.log10(r["rate_K_per_ps"]) for r in reliable]
ys = [r["tg_energy_K"] for r in reliable]
ax.scatter(xs, ys, s=90, color="#1f5fbf", zorder=5, label="énergie-Tg (sous-ensemble fiable 20/10/5 K/ps)")

# 8-seed cloud at 20 K/ps
xseed = math.log10(SC["rate_K_per_ps"])
jit = np.linspace(-0.14, 0.14, len(seed_vals))
ax.scatter([xseed + j for j in jit], seed_vals, s=42, facecolor="none",
           edgecolor="#f0a500", linewidth=1.6, zorder=4,
           label="8 seeds @ 20 K/ps (202–482 K)")

# VFT curve (valid only for q < e^lnK, i.e. the saturation branch) extrapolated to exp rate
qs = np.logspace(math.log10(rate_exp), math.log10(24), 400)
ax.plot(np.log10(qs), [vft_curve(q) for q in qs], color="#1f5fbf", lw=2.2,
        label=f"fit VFT (sature à T₀={vft['T0_K']:.0f} K)")
# linear fit (dashed) — dives below 0 K at the experimental rate (unphysical)
xline = np.array([math.log10(rate_exp), 1.4])
ax.plot(xline, lin["intercept_K"] + lin["slope_K_per_decade"] * xline, color="#1f5fbf",
        lw=1.4, ls="--", label=f"fit linéaire ({lin['slope_K_per_decade']:.0f} K/déc, R²={lin['r2']:.2f})")

# extrapolation markers at the experimental rate
xe = math.log10(rate_exp)
ax.scatter([xe], [ae["tg_extrap_vft_K"]], marker="*", s=260, color="#1f5fbf", zorder=6,
           edgecolor="white", linewidth=0.8)
ax.annotate(f"VFT → {ae['tg_extrap_vft_K']:.0f} K  (+{ae['resid_vft_K']:.0f} vs expt)",
            xy=(xe, ae["tg_extrap_vft_K"]), xytext=(xe + 0.4, ae["tg_extrap_vft_K"] + 42),
            fontsize=9, color="#1f5fbf", weight="bold",
            arrowprops=dict(arrowstyle="->", color="#1f5fbf"))

ax.axvline(xe, color="#888", lw=0.8, ls=":")
ax.text(xe + 0.15, 150, "vitesse\nexpérimentale\n(~10 K/min)", fontsize=8.5, color="#666")

ax.set_xlim(-13.2, 2.2)
ax.set_ylim(130, 500)
ax.set_xlabel("log₁₀ vitesse de refroidissement  (K/ps)")
ax.set_ylabel("Tg (K)")
ax.set_title("Tg vs vitesse de trempe : la tendance existe, mais le bruit ±95 K l'engloutit\n"
             "(le résultat négatif emblématique du projet — H8 réfutée, H9 confirmée)",
             fontsize=12)
ax.legend(loc="upper left", fontsize=8.5, framealpha=0.95)
ax.grid(alpha=0.18)

fig.savefig("figures/synthese/tg_rate_seedscatter_fused.png", dpi=150, bbox_inches="tight", facecolor="white")
print("wrote figures/synthese/tg_rate_seedscatter_fused.png")
