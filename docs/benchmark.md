# Table de benchmark — MACE-OFF vs expérience vs verdict

> Générée par [analysis/make_benchmark_table.py](../analysis/make_benchmark_table.py) : les valeurs
> MACE sont **lues en direct** dans les JSON de résultats (`runs/*/*.json`) ; la colonne expérience et
> les sources sont curées. Les échecs honnêtes (Tg ±95 K, V₀ sur-dense) sont des **lignes à part
> entière** — c'est l'intérêt de la table. Elle rend l'« étoile polaire » du projet quantitative et
> citable plutôt que narrative. Voir la [frontière de capacité](../figures/synthese/capability_frontier.png) et
> l'[Atlas des verdicts](index.html).

| Observable | MACE-OFF (±) | Expérience | Source | Verdict | Caveat de découplage |
|---|---|---|---|---|---|
| Module de compressibilité B₀ (paracétamol, 0 K) | 11,6 GPa | 11,6 GPa (bande 10–12) | Birch–Murnaghan 3e ordre, lit. | H14 ✅ confirmée | MACE a la bonne *courbure* |
| Volume / densité au minimum 0 K (paracétamol) | −7,2 % vs expérience | V₀ = 759,1 Å³/maille | COD 2007205 (150 K) | H5 ❌ réfutée | sur-densification, cutoff 5 Å |
| Volume au minimum 0 K (sorbitol cristal) | -5,1 % vs maille ambiante | CIF température ambiante | COD 2300046 | H15 ❌ réfutée | ≈1–3 % après contraction thermique — le biais NE se transfère pas |
| Densité du verre (sorbitol, ~150 K) | 1,488 ± 0,009 g/cm³ | attendu 2–4 % sous le cristal (~1,489) | repère verre ultrastable (Ediger) | H17 · H5 | à cadrer en déformation réduite |
| Tg (méthode énergie, sorbitol) | 341 ± 95 K (8 seeds) | 270 K | Tg expérimental sorbitol | H8 ❌ · H9 ✅ | trempe ~10¹⁴× trop rapide ; bruit ±95 K |
| Tg (méthode densité, sorbitol) | 301 ± 70 K (8 seeds) | 270 K | Tg expérimental sorbitol | H9 ✅ | même caveat de bruit/rate |
| Saut de capacité calorifique ΔCp (transition) | 0,89 ± 0,10 J/g/K | ~0,9–1,0 J/g/K | ΔCp expérimental sorbitol | H12 ✅ confirmée | différence de deux pentes → le bruit s'annule |
| Distance O···O (liaison H, verre) | 2,842 ± 0,006 Å | ≈ 2,84 Å | valeur expérimentale (polyol) | H17 ✅ | géométrie locale excellente |
| Liaisons H par molécule (donneur, verre) | 4,97 ± 0,07 | ~5 (6 groupes OH) | attendu géométrique | H17 ✅ | réseau H-bond plausible |
| Pic principal S(q) (verre) | 1,13 Å⁻¹ | ≈ 1,41 Å⁻¹ | diffraction | H17 (indicatif) | sous-échantillonné, taille finie (non pondéré) |
| Premier pic RDF-COM (empilement moléculaire, verre) | 6,11 Å | — | — | H17 | 16 molécules → courbe bruitée |
| Énergie de structure inhérente e_IS (verre) | -721,015 eV/atome (SEM 0,29 meV) | — | — | H21 (observable-titre P5) | revendiqué en Δ apparié, jamais en absolu |

**Lecture.** MACE-OFF est fiable là où le verdict est ✅ (B₀, structure locale, thermodynamique ΔCp,
géométrie) et échoue là où il est ❌ — mais chaque échec est *compris* : soit un biais systématique
(V₀, cutoff 5 Å) que le différentiel apparié annule, soit du bruit intrinsèque (Tg ±95 K) que seule la
moyenne sur seeds / le HPC réduit. Aucune revendication de paramètre dynamique **absolu**.
