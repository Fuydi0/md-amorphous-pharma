# Phase 5 — Pré-enregistrement : traitement par pression apparié (sorbitol)

> **Statut : figé pour revue, avant tout run de production.** Ce document engage le
> protocole, les observables, l'estimateur, la taille d'effet cible et les contrôles
> **avant** d'acquérir la moindre donnée, pour que le résultat ne puisse pas être
> réinterprété a posteriori. Toute déviation ultérieure doit être ajoutée en
> post-scriptum daté, pas glissée dans le texte.
>
> Références : `PLAN_phases4-7.md` (section 0 + P5), mémoires
> `thesis-interpretation-phase5`, `p45-eos-pressure-permit`,
> `dynamic-params-need-classical-or-hpc`, `mace-off-paracetamol-accuracy`.
> Outillage : `src/mdtools/pressure.py` (fork + observables + contrôles, helpers purs
> validés sur synthétique), `scripts/phase5_smoke.py` (test de plomberie).

---

## 0. Question, en une phrase

Comprimer un verre de sorbitol → le maintenir juste **sous** Tg → décomprimer à P=0 →
rééquilibrer l'amène-t-il dans un état **plus dense, à e_IS plus basse, à volume libre
plus faible** — qui **persiste** après décompression — plus profond qu'une branche
référence restée à P=0 le **même temps MD**, à **même seed** ?

**Ce qui n'est PAS revendiqué** (à répéter dans le rapport) : aucun Tg, τα, D ou
fragilité *absolus* ; aucun « taux » de relaxation ; aucune comparaison
vieillissement-pression vs vieillissement-thermique « à armes égales ». La formulation
autorisée est exactement : **« la pression atteint mécaniquement un état cinétiquement
inaccessible à P=0 dans le temps MD disponible »** — **jamais** « vieillissement
accéléré » (à P=0 près de Tg la branche référence ne vieillit quasiment pas : mur des
~15 décades).

---

## 1. Potentiel & système (figés)

| Élément | Valeur | Raison |
|---|---|---|
| Potentiel | **MACE-OFF medium, cutoff 5 Å**, `float32` (MD) / `float64` (e_IS) | **OBLIGATOIRE** : même PES que l'e_IS de P4 et que P5b. Changer de cutoff ou de modèle casse la comparabilité. |
| Accélération | `enable_cueq=True` en production | inférence plus rapide, **PES inchangée** (n'affecte pas la physique). Non installé à ce jour → à installer avant production. |
| Système | sorbitol, **16 molécules / 416 atomes** | point optimal wall-clock ; le Δ apparié annule le biais de taille pour les observables **intensives** (e_IS/atome, densité). |
| Verres parents | `runs/phase3e/sorbitol_glass_seed{1001..1008}.xyz` (8 seeds, ~150 K, même protocole de trempe) | seeds indépendants déjà en stock → une **paire par seed**. |
| dtype e_IS | `float64`, minimiseur **LBFGS**, cellule figée, `fmax ≤ 1e-3 eV/Å` | calibré en P4 (float32-float64 écart ~0.95 meV/atome ≈ le scatter inter-snapshot). |

> **Réserve consignée (axe de pression).** La réponse en pression du sorbitol est
> **supposée** transférable depuis le B₀ du paracétamol (11.6 GPa, validé en P4.5) : le
> B₀ du sorbitol n'a **pas** été mesuré car le `float64` requis sature les 16 GB de VRAM
> à 936 atomes (taille minimale-image du cristal). Accepté et documenté. **Levier si on
> veut fermer ce point plus tard** : `cuEquivariance` (empreinte mémoire réduite) pourrait
> rendre le B₀ `float64` du cristal de sorbitol faisable — hors chemin critique de P5.

---

## 2. Protocole de fork — *branch-late / branch-once* (figé)

**Principe.** Un seul point de bifurcation, tardif, après équilibrage commun : les deux
branches partent d'un état **identique** (mêmes positions **et** mêmes vitesses). Toute
différence finale est donc imputable à la seule **histoire en pression**.

```
verre parent (seed s, 150 K)
        │  [1] chauffe + équilibre à P=0, T_hold        (20 ps)
        ▼
  état de fork (T_hold, P=0)  ──────────────  FORK UNIQUE (copie indépendante)
        │                                             │
   RÉFÉRENCE                                       TRAITÉ
   reste à P=0, T_hold                    [2] comprime P=0 → P_cible      (rampe)
   pendant le MÊME wall-time                  maintient à P_cible          (50 ps)
   que le traité                              décomprime P_cible → P=0     (rampe)
        │                                        rééquilibre à P=0         (20 ps)
        │                                             │
        └──────────────  [4] refroidit les DEUX identiquement  ───────────┘
                              T_hold → T_analyse (150 K)          (15 ps)
                              échantillonne à 150 K, P=0          (25 ps, 1 frame/2.5 ps)
                                        │
                              observables sur snapshots décorrélés
```

- La **référence** est le null apparié : elle subit exactement le même nombre de pas MD,
  la même T, le même refroidissement — seule la pression diffère.
- Le refroidissement final commun met les deux branches à **(T, P) identiques** (150 K,
  P=0), donc le Δ mesuré est **purement** l'histoire en pression, à état thermodynamique
  apparié.

---

## 3. Température de maintien T_hold — **350 K** (choisie et justifiée)

> **C'est LE paramètre physique clé de P5, et la principale question ouverte soumise à
> ta validation.** Valeur retenue : **T_hold = 350 K**.

**Raisonnement (interprété sur l'échelle de temps MD, pas expérimentale) :**

- **Tg expérimental du sorbitol ≈ 270 K** (τα = 100 s). Y maintenir serait une **erreur** :
  sur l'échelle MD (~0.1 ns) le système y est **totalement gelé** (τα = 100 s ≫ tout MD)
  → réponse **purement élastique** → densification retenue **nulle**. C'est le mode
  d'échec « trop froid ».
- **Tg apparent en MD** (estimateur énergie, le plus propre) : **~375–404 K** sur l'échelle
  lente/converge (Phase 3.5), ~291 K sur la trempe rapide isolée (Phase 3b, outlier bas) ;
  scatter par trempe **±100 K**. Sur l'échelle MD, le verre ne « dégèle » (τα ~ fenêtre
  d'observation) que vers ce Tg apparent élevé, **pas** vers 270 K.
- **350 K = ~25–50 K sous le Tg apparent MD converge**, et **au-dessus** de Tg
  expérimental : c'est « près-mais-sous Tg » **au sens de l'échelle de temps de la
  simulation** — assez chaud pour une mobilité plastique locale pendant un maintien de
  ~50 ps, assez froid pour rester un **verre** (pas le liquide, équilibré lui à 500 K).
- Garde-fous : **trop froid (≤ 300 K)** → élastique pur, Δ nul ; **trop chaud (≥ 400 K,
  au-dessus du Tg apparent)** → ce n'est plus un verre mais un liquide surfondu qui coule.

**Test intégré.** Le smoke-test est *aussi* une sonde de T_hold : si à 350 K le traité
**récupère totalement** à la décompression (Δρ retenu ≈ 0), monter à **365 K** ; s'il
**coule** (aspect liquide, densité qui dérive sans plateau), descendre à **330 K**. La
décision finale de T_hold sera **verrouillée après le smoke-test**, avant la production.

---

## 4. Ladder de pression (figé)

Unités : 1 GPa = 10 000 bar (`run_npt_mtk` prend des bar ; `pressure.GPA_TO_BAR`).

| Point | GPa | bar | Rôle |
|---|---|---|---|
| Contrôle élastique | **0.05** | 500 | **doit récupérer totalement** au relâchement (teste élastique vs plastique). |
| P1 | 0.1 | 1 000 | bas de gamme, encadre. |
| P2 | 0.5 | 5 000 | encadre 0.8. |
| **P3 — PRIORITAIRE** | **0.8** | **8 000** | **= 800 MPa = la presse grand-volume de la thèse.** Point directement comparable au dispositif expérimental. Garanti même si le budget GPU serre. |
| P4 | 1.0 | 10 000 | encadre 0.8. |
| P5 | 2.0 | 20 000 | **plafond quantitatif hérité de P4.5** (réponse en pression validée jusqu'à ~2.6 GPa ; anisotropie/transition au-delà). Au-dessus = interdit. |

---

## 5. Rampes & durées (fenêtre ns accessible, figées)

| Segment | Durée | Détail |
|---|---|---|
| [1] chauffe + équilibre pré-fork | **20 ps** | 150 K → T_hold via thermostat, P=0. |
| [2a] compression | **rampe à \|dP/dt\| = 0.08 GPa/ps** | rampe **à taux constant** (staircase 10 étages MTK) → 0.8 GPa en 10 ps, 2.0 GPa en 25 ps, etc. Taux constant = variable contrôlée sur tout le ladder. |
| [2b] **maintien** | **50 ps** | fenêtre plastique principale (fixe pour tous les points). |
| [2c] décompression | **rampe à \|dP/dt\| = 0.08 GPa/ps** | symétrique de la compression. |
| [2d] rééquilibrage P=0 | **20 ps** | fixe la densité **retenue** (non-élastique). |
| [3] refroidissement | **15 ps** | T_hold → 150 K, P=0, staircase 8 étages. |
| [4] échantillonnage | **25 ps** | 150 K, P=0, **1 frame / 2.5 ps → 10 snapshots** (on jette le 1ᵉʳ → 9 décorrélés). |

- **Référence** : segment unique à P=0/T_hold d'une durée = **wall-time total du traité**
  (= 2×rampe + 50 + 20), puis mêmes [3]+[4].
- Le timestep est **0.5 fs** (hydrogènes présents + état comprimé près de Tg → marge
  anti-blow-up ; validé en Phase 3).

> **Caveat rate (à rapporter).** 0.08 GPa/ps ≈ 80 MPa/ps ≈ **8×10¹⁰ Pa/s**, soit des
> ordres de grandeur au-dessus de toute presse réelle (MPa/s) — même classe de caveat que
> le taux de trempe. La densification retenue est donc **rate-dépendante** ; on rapporte
> un **différentiel apparié** à taux fixe, pas une valeur absolue. Une sonde de
> sensibilité au taux est une extension secondaire, pas le chemin critique.

---

## 6. Observables — **toutes en déformation réduite** (figées)

Chaque scalaire est mesuré sur les 9 snapshots décorrélés, moyenné, avec SEM
block-averaging (§7). Toutes les densités/volumes sont exprimés **relativement au V₀ de
la branche référence** (`pressure.reduced_density`, `volumetric_strain`,
`retained_densification`), jamais en absolu → le biais V₀ résiduel de MACE (P4.5) s'annule.

| Observable | Fonction | Rôle |
|---|---|---|
| **Δe_IS apparié** (meV/atome) | `landscape.inherent_structure` (float64/LBFGS) → `pressure.paired_delta` | **PRIMAIRE** : profondeur dans le paysage (analogue de l'enthalpie récupérée en DSC). |
| **Δ densité retenue** (réduite) | `pressure.retained_densification` | densification permanente post-décompression. |
| **Δ volume libre** | `freevolume.grid_probe_cavities` (**sonde dure, PALS-analogue** = observable menant) + `voronoi_cell_volumes` (std, second) | budget de vide accessible (Cohen-Turnbull). |
| **Δg(r) / coordination** | `structure.rdf_com` + `pressure.com_coordination` | réarrangement du packing moléculaire. |
| **Δ liaisons H** | `hbonds.count_hbonds` (par molécule + distance O···O) | recâblage du réseau H-bond (cœur cohésif du sorbitol). |
| Δq6 Steinhardt + S(q) | `structure.steinhardt`, `structure.structure_factor` | **null-check cristallisation seulement** (16 mol ne peut héberger un noyau critique → **ne prouve pas** l'absence de cristallisation ; taille finie). |
| *(exploratoire)* courbe E(t)/ρ(t) du maintien | `MDRecorder.rows` des segments | *film* du procédé, **étiquette exploratoire obligatoire** — revendication quantitative **uniquement** sur l'endpoint, jamais sur une pente. |

Toutes ces sorties sont **câblées directement** dans `pressure.static_observables`, appelée
à l'identique par le smoke-test et la production (jamais reconstruites après coup).

---

## 7. Estimateur & puissance (figés)

- **Intra-run** (moyenne d'un segment) : SEM par **block-averaging Flyvbjerg–Petersen**
  (`stats.block_average` via `pressure.equilibrated_mean`) — corrige la corrélation
  temporelle des frames MD. Jamais le SEM naïf.
- **Inter-seed** (le résultat) : **différence appariée same-seed**
  (`stats.paired_difference`) → Δ moyen, SEM, t apparié, |δ|/σ_δ.
- **Puissance** (`stats.n_pairs_for_effect`, `n ≈ 7.85·(σ_δ/δ)²`) :
  **démarrer à 4 paires** (seeds 1001–1004), **mesurer σ_δ** (la vraie inconnue à 16 mol),
  inspecter **|δ|/σ_δ**, n'ajouter des seeds (1005–1008) **que si |δ|/σ_δ < 2**.

**Garde-fou magnitude.** Repère « verre ultrastable » (indométacine, Ediger) : un verre
vraiment relaxé est **~0.8–1.4 % plus dense**, quelques J/g plus bas en enthalpie. Un Δ de
cet ordre est crédible ; un effet **~10× plus grand trahit probablement l'artefact de
sur-densification** → **signaler, pas moyenner**.

---

## 8. Contrôles OBLIGATOIRES (figés — pas des checks post-hoc)

### 🔴 Contrôle n°1 — dérive de sur-densification (priorité absolue)
`pressure.overdensification_drift_control(rho_ref_start, rho_ref_end, rho_treated_end)`.
MACE sur-densifie, et le biais **n'est pas garanti identique** dans les deux branches (le
traité passe du temps chaud **et** comprimé). Donc :
- mesurer la **dérive propre de la branche référence** à P=0 (`rho_ref_end − rho_ref_start`) ;
- **rapporter le Δ traité AU-DESSUS de cette dérive**, jamais brut ;
- `trustworthy=False` (effet < 2× la dérive de fond) ⇒ **signaler, ne pas moyenner**.
- La branche contrôle élastique est nécessaire **mais insuffisante** (elle teste
  plasticité vs élasticité, pas la dérive thermique de fond).

### 🔴 Contrôle n°2 — e_IS et densité couplés par le même potentiel
`pressure.eis_vs_density_fit` (sur (ρ, e_IS) poolés du **ladder entier**) +
`pressure.eis_excess_delta`. Si MACE est trop attractif à haute densité, une IS plus dense
reçoit une e_IS spurieusement basse → « e_IS plus basse » ré-encode « plus dense ». Donc :
- ajuster la pente e_IS(ρ) sur le ladder ;
- décomposer Δe_IS en **part expliquée par la densité** (`pente·Δρ`) et **excès** ;
- le signal ne compte que si l'**excès** survit (négatif **et** hors du SEM inter-seed).
- **Ne PAS compter Δe_IS et Δρ comme deux confirmations indépendantes.**

---

## 9. Garde-fou convergence (mode d'échec connu)
`pressure.convergence_ok` exige `converged==True` **ET** `fmax_final ≤ 1e-3 eV/Å` sur
**chaque** relaxation e_IS. Une relaxation sous-convergée rendant un joli chiffre est
précisément le piège corrigé sur le paracétamol (mémoire `mace-off-paracetamol-accuracy`).
Toute frame non convergée invalide le run (`smoke` renvoie exit 1).

---

## 10. Plan d'exécution étagé (respecte le budget ~4–8 jours-GPU)

| Étape | Contenu | Coût estimé | Livrable |
|---|---|---|---|
| **0. Smoke-test** | 1 paire, holds courts, `scripts/phase5_smoke.py` | ~2 h (voir §11) | plomberie validée + décision T_hold verrouillée |
| **A. Cœur** | **0.8 GPa × 4 paires** (seeds 1001–1004) | ~3–4 jours-GPU | go/no-go + **σ_δ mesuré** + Δ à la condition thèse |
| **B. Ladder** | {0.05, 0.1, 0.5, 1.0, 2.0} GPa × 1 paire | ~3–4 jours-GPU | courbe dose-réponse Δ(P) + fit e_IS(ρ) du Contrôle n°2 |
| **C. Top-up** | +seeds là où **\|δ\|/σ_δ < 2** | conditionnel | résolution statistique du/des point(s) limite(s) |

Chaque étape est validée avant la suivante (on lit σ_δ à l'étape A avant d'engager B/C).

---

## 11. Estimation wall-clock (depuis les timings connus)

Base mesurée (Phase 3.5, 416 atomes, `float32`, MACE-OFF medium, **sans** cueq) :
**~142 ms/pas** (nuit, faible contention) → **~840 ms/pas** (jour, forte contention).

- **MD par paire** : 20 (pré-fork) + 2×90 (traité+réf) + 2×40 (refroid.+éch.) = **280 ps**
  = **560 000 pas** à 0.5 fs.
- **e_IS par paire** : 9 frames × 2 branches × ~350 pas LBFGS `float64` ≈ **~0.5 h** (mineur).

| Scénario | ms/pas | **par paire** | **cœur (4 p.)** | **cœur+ladder (~9 p.)** |
|---|---|---|---|---|
| Optimiste (cueq + nuit, ~100 ms) | 100 | ~16 h | ~2.7 j | ~6 j |
| Nuit sans cueq (142 ms) | 142 | ~22 h | ~3.7 j | ~8.3 j |
| ⚠ Jour, forte contention (840 ms) | 840 | ~5.5 j | *irréaliste* | *irréaliste* |

**Conséquence dure : P5 doit tourner en GPU dédié / de nuit, cueq activé.** Sous contention
diurne le coût explose (×6) et rend le ladder infaisable. C'est cohérent avec la fourchette
« ~4–8 jours-GPU » du plan.

**Smoke-test** (holds courts, défauts du script) : ~23 ps MD (46 000 pas) + 4 relaxations
e_IS ≈ **~2 h** (optimiste) à ~4 h (contention).

---

## 12. Arbre de décision (figé)

1. **Smoke-test** : plomberie OK ? effet visible dans le bon sens (traité plus dense /
   e_IS plus basse) ? T_hold donne du **plastique retenu** (Δρ ≠ 0) sans couler ?
   → sinon ajuster T_hold (§3) et re-smoke. **Pas de production tant que ça n'est pas net.**
2. **Étape A (4 paires @ 0.8 GPa)** : mesurer σ_δ. Si **|δ|/σ_δ ≥ 2** sur e_IS **et** ρ →
   signal robuste. Sinon → étape C (top-up seeds) avant de conclure.
3. **Contrôle n°1** : effet > 2× la dérive de fond ? sinon **signaler** (non concluant).
4. **Contrôle n°2** : l'excès Δe_IS survit à densité appariée ? sinon → **une seule**
   confirmation (densité), pas deux.
5. **Garde-fou magnitude** : Δρ dans ~0.8–1.4 % (crédible) ou ~10× (artefact → signaler).
6. **Ladder (B)** : Δ croît-il de façon monotone avec P ? le contrôle élastique (0.05 GPa)
   **récupère-t-il totalement** ? (sinon, la ligne de base plastique est suspecte).

---

## 13. Réserves consignées (à répéter dans le rapport)
- (a) aucun paramètre dynamique **absolu** revendiqué ;
- (b) tout nombre est une **différence appariée** ou est étiqueté **exploratoire** ;
- (c) l'artefact de sur-densification de MACE est **quantifié et soustrait** (Contrôle n°1),
  pas ignoré ;
- (d) formulation **« la pression atteint mécaniquement un état cinétiquement inaccessible
  à P=0 »**, jamais « vieillissement accéléré » ;
- (e) axe de pression du sorbitol **supposé** depuis le B₀ paracétamol (non mesuré,
  `float64` bloqué en VRAM à 936 atomes) — accepté, `cuEquivariance` noté comme levier futur.

---

## PS-1 — Résultat du smoke-test (2026-07-02)

`scripts/phase5_smoke.py --seed 1001 --p-gpa 0.8 --t-hold 350`, holds courts
(pré-fork 2 / compr. 1 / maintien 2 / décompr. 1 / rééq. 2 ps), 3 snapshots/branche.
Sortie : `runs/phase5/smoke_seed1001_p0.8GPa.json`, log `runs/phase5/smoke_seed1001.log`.
**1 paire, holds courts → smell test, PAS un résultat.**

**Plomberie : OK de bout en bout.** Fork OK ; MTK tient la pression (7916/8000 bar sous
charge) ; densification retenue mesurée ; **toutes les relaxations e_IS convergées**
(fmax 8.6–9.9e-4 ≤ 1e-3) ; Contrôles n°1/n°2 câblés et numériques ; JSON sauvé ; exit 0.
**Wall = 79.8 min** (~91 ms/pas, machine au repos → **plus rapide que l'estimation
§11**, qui reste conservatrice).

**T_hold = 350 K → VERROUILLÉ.** Régime **plastique** confirmé : densification retenue
**+1.66 %** à 150 K/P=0 (traité 1.499 vs réf. 1.474), survit au refroidissement, pas
d'écoulement/collapse. Ni « trop froid » (élastique nul) ni « trop chaud »
(liquide). Réserve : la branche référence **dérive** de +0.0066 g/cm³ en 6 ps
(sur-densification MACE à 350 K/P=0) — c'est exactement ce que traque le Contrôle n°1,
et ce sera plus grand sur un maintien de 90 ps.

**Sens des effets (dans le bruit, mais cohérents) :** Δvolume-libre −, Δvoronoi-std
−0.9 Å³ (queue lâche resserrée), ΔCOM-coordination +0.33 → tous **cohérents avec « plus
dense »**. **⚠ Δe_IS = +0.55 meV/atome (POSITIF)**, et Contrôle n°2 : pente e_IS(ρ)
**positive** (+0.018 eV/(g/cm³)), part densité +0.45, **excès à densité appariée +0.10
meV/atome ≈ 0**. Lecture : la densification est **mécanique** (état plus dense poussé sur
le mur répulsif), **pas** un bassin plus profond — cohérent avec la physique ΔV>0 de la
thèse (état dense **cinétiquement piégé**, pas relaxé). Chiffres dans le bruit à 1 paire/3
frames (SEM e_IS ~1.2 meV/atome en P4) → **non concluant**, mais **oriente le cadrage** :
l'observable-titre Δe_IS pourrait sortir ~0/positive, ce qui serait un **résultat
légitime**, et le vrai discriminant devient l'**excès de Contrôle n°2 sur maintien long**.

**Magnitude :** +1.66 % retenu = même ordre que le repère ultrastable (0.8–1.4 %),
**pas** un artefact ×10.

**Wall-clock révisé (machine au repos, sans cueq) :** ~91 ms/pas → ~14 h/paire → **cœur
(4 paires) ≈ 2.4 j**, cœur+ladder ≈ 5–6 j ; sous cueq, moins.

---

## PS-2 — Design affiné + réglage cueq (2026-07-03)

### cuEquivariance — **adopté partout** (réglage retenu)
Installé (cu13 : `cuequivariance 0.10.0` + `cuequivariance-ops-torch-cu13`, matche
torch 2.12.1+cu130). **Vérif single-point** sur le verre 416 atomes (seed1001) :
- **float64** (le chemin **e_IS**, observable primaire) : cueq ≡ non-cueq à **1e-6
  meV/atome** → **exact**.
- **float32** (MD) : écart **0.15 meV/atome** = rounding float32 (ordre d'accumulation),
  confirmé bénin par le float64 exact ; **≪ 1.2 meV/atome**.

**Règle figée : cueq activé partout (MD float32 + e_IS float64), de façon cohérente ;
ne jamais mélanger cueq/non-cueq dans une comparaison.** Le smoke pré-cueq reste
comparable (son e_IS float64 est numériquement identique à cueq-float64). `enable_cueq=True`
dans `make_mace_off_calc`.

### Étape 0.5 — Sonde d'approfondissement (insérée avant le cœur)
Le smoke a montré **« plus dense mais pas plus profond »** (Δe_IS ≈ 0, excès Contrôle n°2
≈ 0, pente e_IS(ρ) **positive** → densification **mécanique**). Avant d'engager 4 paires,
on tranche la question : **le verre s'approfondit-il si on lui laisse plus de temps sous
pression ?**

`scripts/phase5_probe.py` : **1 seed (1001), 0.8 GPa, UN maintien long ~200 ps**,
échantillonnant e_IS + densité aux checkpoints {0, 50, 100, 150, 200} ps **en cours de
maintien** (cellule figée à la maille comprimée, micro-fenêtres de 6 ps → 3 frames chacune).
Un seul run donne toute la courbe **Δe_IS(t_hold)**, **Δρ(t_hold)** et l'**excès du Contrôle
n°2** (déformation-corrigé) vs temps de maintien. Garde-fou convergence conservé (exit 1 si
une relaxation e_IS échoue). Pas de décompression (approfondissement **sous** pression = le
prérequis ; la version retenue/décomprimée serait un suivi ciblé).

**Lecture de la courbe → décision cœur :**
- **excès ↓ avec t_hold** → l'approfondissement est réel mais lent → **allonger le maintien
  du cœur** au-delà des 50 ps pré-enregistrés (durée fixée depuis la courbe).
- **courbe plate** → pas d'approfondissement accessible **OU** « trop froid sous pression » :
  0.8 GPa monte le Tg de ~80 K (100 K/GPa) → **350 K est relativement froid sous 0.8 GPa**
  (sous le Tg décalé ~370–440 K). Rapporter les **deux** lectures ; ne pas surclaimer
  « approfondissement impossible ». Suivi possible : sonde à T_hold plus chaud (ex. 380–400 K)
  **sous pression**.

> **Conséquence sur l'observable-titre.** Δe_IS pourrait légitimement sortir **~0/positive** :
> ce serait le **résultat** (la pression densifie mécaniquement sans approfondir le paysage
> aux échelles accessibles), cohérent avec la physique ΔV>0 de la thèse — **pas** un échec.
> Le discriminant fin reste l'**excès du Contrôle n°2**, mesuré ici en fonction de t_hold.

*(La durée de maintien recommandée pour le cœur et le résultat chiffré de la sonde seront
consignés en PS-3 à la fin du run.)*

---

## PS-3 — Résultat de la sonde : **l'approfondissement est réel, et il sature ~100–150 ps** (2026-07-03)

`scripts/phase5_probe.py --seed 1001 --p-gpa 0.8 --t-hold 350`, maintien 200 ps, cueq,
exit 0, **toutes les relaxations e_IS convergées**. Sortie
`runs/phase5/probe_seed1001_p0.8GPa.json`, figure `figures/phase5_probe_deepening.png`.

| t_hold (ps) | ρ (sous 0.8 GPa) | Δe_IS brut | **excès (densité-corrigé, Contrôle n°2)** |
|---|---|---|---|
| 0 | 1.534 | 0.00 | 0.00 |
| 50 | 1.564 | −1.86 | **−1.30** |
| 100 | 1.557 | −2.28 | **−1.85** |
| 150 | 1.548 | −2.31 | **−2.05** |
| 200 | 1.551 | −2.34 | **−2.02** |
*(meV/atome ; SEM par checkpoint 0.05–0.18 meV/atome sur 3 frames)*

**Verdict : le smoke se trompait par manque de temps.** À 2 ps, pas d'approfondissement ;
à ~100–150 ps, le verre **s'approfondit de ~2 meV/atome** et l'**excès densité-corrigé
survit** (−2.0 meV/atome, soit ~86 % du signal brut → **vrai vieillissement, pas
densification**). Preuve indépendante : la **densité redescend** de +2.0 % (50 ps) à +1.1 %
(200 ps) **pendant que** e_IS continue de baisser → e_IS et ρ **découplés** → ce n'est pas
mécanique. La courbe **sature vers 100–150 ps** (50 ps ne capte que 64 % de l'excès ; 100 ps
92 % ; 150 ps 100 %). Pas « trop froid sous pression » — 350 K suffit à activer les modes
accessibles en MD sous 0.8 GPa, qui s'épuisent ensuite (mur des décades).

**→ Durée de maintien du cœur RÉVISÉE : 50 ps → `hold_ps = 150 ps`** (capte le plateau
complet ; 100 ps = repli à 92 % si le budget serre). Le reste du protocole §5 inchangé.
Le cœur mesurera si ce bassin plus profond **survit à la décompression** (retenu à P=0) — la
sonde n'a mesuré que l'approfondissement **sous** pression (prérequis).

**cueq mesuré : ~34 ms/pas** (2.7× plus rapide que 91 ms non-cueq). Coût cœur révisé
(maintien 150 ps → 480 ps/paire = 960 k pas) : **~9 h/paire → cœur 4 paires ≈ 1.5 j**.
