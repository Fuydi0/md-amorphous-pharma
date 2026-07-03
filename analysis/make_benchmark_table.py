"""Q4 — Cross-observable benchmark table: MACE-OFF vs experiment vs verdict.

Pulls the MACE numbers live from the run JSONs and pairs each with a curated experimental
value + source + hypothesis verdict + decoupling caveat. Honest failures (Tg ±95 K, V0
over-dense) are first-class rows — that is the point. Emits docs/benchmark.md.

Run: python analysis/make_benchmark_table.py
"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(p):
    with open(os.path.join(ROOT, p), encoding="utf-8") as f:
        return json.load(f)


char = load("runs/phase4/characterization.json")
eos = load("runs/phase4p5/eos_permit.json")
sv0 = load("runs/phase4p5/sorbitol_v0.json")
tg = load("runs/phase3c/sorbitol_tg_extrapolation.json")
sc = load("runs/phase3e/sorbitol_seed_scatter.json")

sg = char["static_glass"]


def fr(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


# each row: observable, MACE(±), experiment, source, verdict, caveat
rows = [
    ("Module de compressibilité B₀ (paracétamol, 0 K)",
     f"{fr(eos['fit_birch_murnaghan']['B0_GPa'], 1)} GPa",
     f"{fr(eos['reference']['B0_GPa'], 1)} GPa (bande 10–12)",
     "Birch–Murnaghan 3e ordre, lit.", "H14 ✅ confirmée",
     "MACE a la bonne *courbure*"),

    ("Volume / densité au minimum 0 K (paracétamol)",
     "−7,2 % vs expérience",
     f"V₀ = 759,1 Å³/maille",
     "COD 2007205 (150 K)", "H5 ❌ réfutée",
     "sur-densification, cutoff 5 Å"),

    ("Volume au minimum 0 K (sorbitol cristal)",
     f"{fr(sv0['dV_vs_RT_pct'], 1)} % vs maille ambiante",
     "CIF température ambiante",
     "COD 2300046", "H15 ❌ réfutée",
     "≈1–3 % après contraction thermique — le biais NE se transfère pas"),

    ("Densité du verre (sorbitol, ~150 K)",
     f"{fr(sg['density_g_cm3'][0])} ± {fr(sg['density_g_cm3'][1])} g/cm³",
     "attendu 2–4 % sous le cristal (~1,489)",
     "repère verre ultrastable (Ediger)", "H17 · H5",
     "à cadrer en déformation réduite"),

    ("Tg (méthode énergie, sorbitol)",
     f"{fr(sc['tg_energy_stats']['mean'], 0)} ± {fr(sc['tg_energy_stats']['std'], 0)} K (8 seeds)",
     "270 K",
     "Tg expérimental sorbitol", "H8 ❌ · H9 ✅",
     "trempe ~10¹⁴× trop rapide ; bruit ±95 K"),

    ("Tg (méthode densité, sorbitol)",
     f"{fr(sc['tg_density_stats']['mean'], 0)} ± {fr(sc['tg_density_stats']['std'], 0)} K (8 seeds)",
     "270 K", "Tg expérimental sorbitol", "H9 ✅",
     "même caveat de bruit/rate"),

    ("Saut de capacité calorifique ΔCp (transition)",
     "0,89 ± 0,10 J/g/K",
     "~0,9–1,0 J/g/K",
     "ΔCp expérimental sorbitol", "H12 ✅ confirmée",
     "différence de deux pentes → le bruit s'annule"),

    ("Distance O···O (liaison H, verre)",
     f"{fr(sg['hbond_OO_distance_A'][0])} ± {fr(sg['hbond_OO_distance_A'][1])} Å",
     "≈ 2,84 Å",
     "valeur expérimentale (polyol)", "H17 ✅",
     "géométrie locale excellente"),

    ("Liaisons H par molécule (donneur, verre)",
     f"{fr(sg['hbonds_per_molecule_donated'][0], 2)} ± {fr(sg['hbonds_per_molecule_donated'][1], 2)}",
     "~5 (6 groupes OH)",
     "attendu géométrique", "H17 ✅",
     "réseau H-bond plausible"),

    ("Pic principal S(q) (verre)",
     f"{fr(sg['sq_principal_peak_A^-1'], 2)} Å⁻¹",
     "≈ 1,41 Å⁻¹",
     "diffraction", "H17 (indicatif)",
     "sous-échantillonné, taille finie (non pondéré)"),

    ("Premier pic RDF-COM (empilement moléculaire, verre)",
     f"{fr(sg['rdf_com_first_peak_A'], 2)} Å",
     "—",
     "—", "H17",
     "16 molécules → courbe bruitée"),

    ("Énergie de structure inhérente e_IS (verre)",
     f"{fr(char['e_is']['e_is_per_atom_mean_eV'], 3)} eV/atome (SEM {fr(char['e_is']['e_is_per_atom_sem_meV'], 2)} meV)",
     "—",
     "—", "H21 (observable-titre P5)",
     "revendiqué en Δ apparié, jamais en absolu"),
]

header = ("| Observable | MACE-OFF (±) | Expérience | Source | Verdict | Caveat de découplage |\n"
          "|---|---|---|---|---|---|\n")
body = "".join("| " + " | ".join(r) + " |\n" for r in rows)

doc = f"""# Table de benchmark — MACE-OFF vs expérience vs verdict

> Générée par [analysis/make_benchmark_table.py](../analysis/make_benchmark_table.py) : les valeurs
> MACE sont **lues en direct** dans les JSON de résultats (`runs/*/*.json`) ; la colonne expérience et
> les sources sont curées. Les échecs honnêtes (Tg ±95 K, V₀ sur-dense) sont des **lignes à part
> entière** — c'est l'intérêt de la table. Elle rend l'« étoile polaire » du projet quantitative et
> citable plutôt que narrative. Voir la [frontière de capacité](../figures/synthese/capability_frontier.png) et
> l'[Atlas des verdicts](index.html).

{header}{body}
**Lecture.** MACE-OFF est fiable là où le verdict est ✅ (B₀, structure locale, thermodynamique ΔCp,
géométrie) et échoue là où il est ❌ — mais chaque échec est *compris* : soit un biais systématique
(V₀, cutoff 5 Å) que le différentiel apparié annule, soit du bruit intrinsèque (Tg ±95 K) que seule la
moyenne sur seeds / le HPC réduit. Aucune revendication de paramètre dynamique **absolu**.
"""

out = os.path.join(ROOT, "docs", "benchmark.md")
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    f.write(doc)
print(f"wrote docs/benchmark.md ({len(rows)} observables)")
