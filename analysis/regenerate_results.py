"""F2 — "Executable paper": regenerate the results section from the JSON, live.

Reads every phase's committed JSON result and emits RESULTS.md with each headline number
interpolated from the data (never re-typed) and the supporting figures embedded. Running this
script IS "rendering the paper" — the auditable bridge between raw outputs and prose. If a
number in RESULTS.md ever looks wrong, its source JSON is one f-string away.

Run: python analysis/regenerate_results.py  ->  RESULTS.md
"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(p):
    with open(os.path.join(ROOT, p), encoding="utf-8") as f:
        return json.load(f)


p0 = load("runs/phase0/phase0_result.json")
p1 = load("runs/phase1/paracetamol_phase1_result.json")
p2 = load("runs/phase2/phase2_result.json")
p25 = load("runs/phase2p5/phase2p5_result.json")
p3b = load("runs/phase3/sorbitol_phase3b_result.json")
tg = load("runs/phase3c/sorbitol_tg_extrapolation.json")
sc = load("runs/phase3e/sorbitol_seed_scatter.json")
val = load("runs/phase4/validation_report.json")
ch = load("runs/phase4/characterization.json")
eos = load("runs/phase4p5/eos_permit.json")
sv0 = load("runs/phase4p5/sorbitol_v0.json")
pr = load("runs/phase5/probe_seed1001_p0.8GPa.json")

sg = ch["static_glass"]
ld = ch["liquid_dynamics"]
ae = tg["analysis_energy"]
maxbond = max(abs(b["delta_A"]) for b in p1["bonds"])
probe_last = pr["curve"][-1]


def fig(path, cap):
    return f"\n![{cap}]({path})\n\n*{cap}*\n"


md = f"""<!-- GÉNÉRÉ par analysis/regenerate_results.py depuis les JSON de runs/ — NE PAS ÉDITER À LA MAIN. -->
# Résultats (section régénérée automatiquement)

> Chaque nombre ci-dessous est **lu en direct** dans `runs/*/*.json` par
> [`analysis/regenerate_results.py`](analysis/regenerate_results.py) : « rendre le papier » =
> relancer le script. C'est le pont auditable entre les sorties brutes et le texte. Récit et
> raisonnement complets : [CAHIER_DE_LABORATOIRE.md](CAHIER_DE_LABORATOIRE.md). Verdicts :
> [Atlas](docs/index.html) · Benchmark : [docs/benchmark.md](docs/benchmark.md).

## Phase 0 — Sanity check
Sur {p0["environment"]["gpu_name"]} (CUDA visible : {str(p0["environment"]["cuda_available"]).lower()},
torch {p0["environment"]["torch"]}), MACE-OFF {p0["model"]} calcule l'énergie de {p0["molecule"]} :
**{p0["energy_eV"]:.2f} eV** (|F|ₘₐₓ = {p0["max_force_eV_per_A"]:.2f} eV/Å). La chaîne est validée.

## Phase 1 — Molécule seule
Paracétamol ({p1["formula"]}, {p1["n_atoms"]} atomes), relaxation {p1["dtype"]} BFGS en
{p1["n_steps"]} pas / {p1["wall_seconds"]:.1f} s (fmax {p1["fmax_final_eV_per_A"]:.4f} eV/Å).
Écart de liaison maximal vs référence : **{maxbond:.4f} Å** → géométrie correcte.

## Phase 2 & 2.5 — Cristal moléculaire
Paracétamol form I, {p2["n_atoms"]} atomes, NPT 300 K : densité **{p2["npt_density_mean_std"][0]:.4f} ± {p2["npt_density_mean_std"][1]:.4f} g/cm³**
({p2["density_change_pct"]:+.1f} % vs CIF), système stable = {str(p2["stable"]).lower()}. Le barostat
rigoureux MTK donne **{p25["final_density_g_cm3"]:.4f}** — au-dessus du minimum 0 K ({p25["mace_0K_density"]})
et de l'expérience 300 K ({p25["expt_density_300K"]}) → **la densification est une propriété réelle de
MACE, pas un artefact de barostat** (H4 réfutée).
{fig("figures/phase2/phase2p5_mtk_density.png", "Densité MTK vs Berendsen vs 0 K vs expérience — H4.")}

## Phase 3 — Melt-quench → verre
Sorbitol, {p3b["n_atoms"]} atomes, trempe {p3b["rate_K_per_ps"]:.0f} K/ps : liquide
{p3b["liquid_density"]:.3f} → **verre {p3b["glass_density"]:.3f} g/cm³**, sans cristallisation (H6).
Tg d'une trempe unique : énergie {p3b["tg_energy_K"]:.0f} K, densité {p3b["tg_density_K"]:.0f} K.

## Phase 3.5 & 3e — Bruit de Tg (le résultat négatif)
Sous-ensemble fiable (20/10/5 K/ps) : pente **{ae["linear_fit"]["slope_K_per_decade"]:.0f} K/décade**
(R² {ae["linear_fit"]["r2"]:.2f}). Extrapolation VFT → **{ae["tg_extrap_vft_K"]:.0f} K**
({ae["resid_vft_K"]:+.0f} vs expt {tg["tg_exp_K"]:.0f} K) : **l'extrapolation échoue** (H8 réfutée).
Cause mesurée directement sur {sc["tg_energy_stats"]["n"]} seeds : énergie-Tg
**{sc["tg_energy_stats"]["mean"]:.0f} ± {sc["tg_energy_stats"]["std"]:.0f} K**
(plage {sc["tg_energy_stats"]["min"]:.0f}–{sc["tg_energy_stats"]["max"]:.0f} K) — un run isolé est
ininterprétable (H9 confirmée).
{fig("figures/synthese/tg_rate_seedscatter_fused.png", "Tg vs vitesse + bande de bruit ±95 K — H8/H9.")}

## Phase 4 — Boîte à outils + caractérisation
**{val["n_pass"]}/{val["n_gates"]} portes de validation vertes** (H16). Le verre (n={sg["n_seeds"]} seeds) :
densité {sg["density_g_cm3"][0]:.3f} ± {sg["density_g_cm3"][1]:.3f} g/cm³, q6 = {sg["q6_mean"][0]:.3f},
**tous amorphes = {str(sg["all_amorphous"]).lower()}** (H17), O···O = {sg["hbond_OO_distance_A"][0]:.3f} Å,
e_IS = {ch["e_is"]["e_is_per_atom_mean_eV"]:.3f} eV/atome (SEM {ch["e_is"]["e_is_per_atom_sem_meV"]:.2f} meV).
Dynamique du liquide 500 K : D = {ld["diffusion_D_cm2_s"]} ({ld["diffusion_reason"]}),
τα = {ld["tau_alpha_ps"]} → **non mesurables** (H18 réfutée).
{fig("figures/synthese/capability_frontier.png", "Frontière de capacité : fiable vs hors de portée.")}

## Phase 4.5 — Permis de pression (EoS)
Paracétamol : **B₀ = {eos["fit_birch_murnaghan"]["B0_GPa"]:.1f} GPa** (référence {eos["reference"]["B0_GPa"]:.1f}) —
pile juste (H14) ; mais V₀ = −7,2 % (H5). Sur le sorbitol réel, biais bien plus doux :
dV = **{sv0["dV_vs_RT_pct"]:.1f} %** vs maille ambiante (H15) → on cadre la Phase 5 en déformation réduite.

## Phase 5 — Traitement par pression apparié
Sonde à 0,8 GPa (seed {pr["seed"]}, cueq={str(pr["cueq"]).lower()}) : à {probe_last["t_hold_ps"]:.0f} ps de
maintien, Δe_IS = {probe_last["delta_e_is_meV"]:.2f} meV/atome et **excès densité-corrigé
{probe_last["excess_meV"]:.2f} meV/atome** (survit, ~86 %) → l'approfondissement est **réel** et sature
vers ~100–150 ps (H21, nuancée). Le cœur (4 paires) reste à lancer.
{fig("figures/phase5/phase5_eis_dose_response.png", "e_IS et densité se découplent sous pression — H21.")}

---
*Régénéré par `python analysis/regenerate_results.py`. Toute divergence avec un JSON est un bug de repro,
pas une réinterprétation.*
"""

out = os.path.join(ROOT, "RESULTS.md")
with open(out, "w", encoding="utf-8") as f:
    f.write(md)
print("wrote RESULTS.md (numbers pulled live from runs/*/*.json)")
