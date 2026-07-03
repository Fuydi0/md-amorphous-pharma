<!-- GÉNÉRÉ par analysis/regenerate_results.py depuis les JSON de runs/ — NE PAS ÉDITER À LA MAIN. -->
# Résultats (section régénérée automatiquement)

> Chaque nombre ci-dessous est **lu en direct** dans `runs/*/*.json` par
> [`analysis/regenerate_results.py`](analysis/regenerate_results.py) : « rendre le papier » =
> relancer le script. C'est le pont auditable entre les sorties brutes et le texte. Récit et
> raisonnement complets : [CAHIER_DE_LABORATOIRE.md](CAHIER_DE_LABORATOIRE.md). Verdicts :
> [Atlas](docs/index.html) · Benchmark : [docs/benchmark.md](docs/benchmark.md).

## Phase 0 — Sanity check
Sur NVIDIA GeForce RTX 4080 SUPER (CUDA visible : true,
torch 2.12.1+cu130), MACE-OFF medium calcule l'énergie de H2O :
**-2081.12 eV** (|F|ₘₐₓ = 0.65 eV/Å). La chaîne est validée.

## Phase 1 — Molécule seule
Paracétamol (C8H9NO2, 20 atomes), relaxation float64 BFGS en
29 pas / 2.9 s (fmax 0.0095 eV/Å).
Écart de liaison maximal vs référence : **0.0165 Å** → géométrie correcte.

## Phase 2 & 2.5 — Cristal moléculaire
Paracétamol form I, 320 atomes, NPT 300 K : densité **1.3363 ± 0.0017 g/cm³**
(+1.1 % vs CIF), système stable = true. Le barostat
rigoureux MTK donne **1.3430** — au-dessus du minimum 0 K (1.3225)
et de l'expérience 300 K (1.293) → **la densification est une propriété réelle de
MACE, pas un artefact de barostat** (H4 réfutée).

![Densité MTK vs Berendsen vs 0 K vs expérience — H4.](figures/phase2/phase2p5_mtk_density.png)

*Densité MTK vs Berendsen vs 0 K vs expérience — H4.*


## Phase 3 — Melt-quench → verre
Sorbitol, 416 atomes, trempe 40 K/ps : liquide
1.335 → **verre 1.447 g/cm³**, sans cristallisation (H6).
Tg d'une trempe unique : énergie 291 K, densité 362 K.

## Phase 3.5 & 3e — Bruit de Tg (le résultat négatif)
Sous-ensemble fiable (20/10/5 K/ps) : pente **50 K/décade**
(R² 0.89). Extrapolation VFT → **366 K**
(+96 vs expt 270 K) : **l'extrapolation échoue** (H8 réfutée).
Cause mesurée directement sur 8 seeds : énergie-Tg
**341 ± 95 K**
(plage 202–482 K) — un run isolé est
ininterprétable (H9 confirmée).

![Tg vs vitesse + bande de bruit ±95 K — H8/H9.](figures/synthese/tg_rate_seedscatter_fused.png)

*Tg vs vitesse + bande de bruit ±95 K — H8/H9.*


## Phase 4 — Boîte à outils + caractérisation
**20/20 portes de validation vertes** (H16). Le verre (n=8 seeds) :
densité 1.488 ± 0.009 g/cm³, q6 = 0.319,
**tous amorphes = true** (H17), O···O = 2.842 Å,
e_IS = -721.015 eV/atome (SEM 0.29 meV).
Dynamique du liquide 500 K : D = None (no diffusive regime (sub-diffusive/arrested)),
τα = None → **non mesurables** (H18 réfutée).

![Frontière de capacité : fiable vs hors de portée.](figures/synthese/capability_frontier.png)

*Frontière de capacité : fiable vs hors de portée.*


## Phase 4.5 — Permis de pression (EoS)
Paracétamol : **B₀ = 11.6 GPa** (référence 11.6) —
pile juste (H14) ; mais V₀ = −7,2 % (H5). Sur le sorbitol réel, biais bien plus doux :
dV = **-5.1 %** vs maille ambiante (H15) → on cadre la Phase 5 en déformation réduite.

## Phase 5 — Traitement par pression apparié
Sonde à 0,8 GPa (seed 1001, cueq=true) : à 200 ps de
maintien, Δe_IS = -2.34 meV/atome et **excès densité-corrigé
-2.02 meV/atome** (survit, ~86 %) → l'approfondissement est **réel** et sature
vers ~100–150 ps (H21, nuancée). Le cœur (4 paires) reste à lancer.

![e_IS et densité se découplent sous pression — H21.](figures/phase5/phase5_eis_dose_response.png)

*e_IS et densité se découplent sous pression — H21.*


---
*Régénéré par `python analysis/regenerate_results.py`. Toute divergence avec un JSON est un bug de repro,
pas une réinterprétation.*
