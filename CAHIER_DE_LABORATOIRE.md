# Cahier de laboratoire — MD des solides pharmaceutiques amorphes

> **Quoi.** Journal de bord d'un labo perso d'apprentissage et de prototypage : dynamique
> moléculaire (MD) avec potentiels interatomiques appris (MLIP, ici **MACE-OFF**), appliquée
> aux **solides organiques pharmaceutiques amorphes (verres)**. Objectif : construire, phase
> par phase, un pipeline qui va d'une molécule isolée jusqu'à un solide amorphe trempé sous
> pression, en apprenant la physique MD au passage.
>
> **Pourquoi ce cahier.** Garder la trace non seulement de *ce qu'on a fait*, mais de *ce
> qu'on a pensé* : les hypothèses posées, la façon dont on y a répondu, et les erreurs qu'on
> a corrigées. C'est un carnet de recherche, pas une doc d'API.
>
> **Contexte thèse.** Répétition générale méthodologique avant un doctorat à Strathclyde
> (démarrage oct. 2026) : *« Accelerating structural relaxation in amorphous solids through
> pressure-treatment »*. Ce travail MD **n'est pas** la thèse — c'est le banc d'essai.
>
> **Matériel.** Station unique : RTX 4080 SUPER (16 Go VRAM), Ryzen 9800X3D (8 cœurs), 32 Go
> RAM. Pas de cluster. La **VRAM est la contrainte dure** (quelques milliers d'atomes max avec
> MACE) et le **temps de simulation** l'autre (ns, pas µs).
>
> **Documents liés.** [CLAUDE.md](CLAUDE.md) (brief projet + conventions), [README.md](README.md)
> (installation), [PLAN_phases4-7.md](PLAN_phases4-7.md) (plan détaillé des phases 4 à 7),
> `runs/phase5/PREREGISTRATION.md` (pré-enregistrement Phase 5).
>
> **Période couverte.** 2026-06-29 → 2026-07-03.

---

## Comment lire ce cahier

Le document est à la fois **chronologique** (§3, un journal daté phase par phase) et
**thématique** (§1 la ligne directrice, §2 le registre des hypothèses, §4 la doctrine de
méthode). Si tu ne dois lire qu'une chose : **§1 (l'étoile polaire)** puis **§2 (le registre
des hypothèses)**. Le reste développe.

Chaque entrée de journal suit le même gabarit : **Question → Hypothèse → Méthode → Résultat
(chiffré) → Verdict → Fichiers**. Les caveats honnêtes (ce qu'on **ne** revendique **pas**) sont
conservés tels quels : c'est le cœur de la valeur scientifique du carnet.

Les **figures embarquées ne sont pas décoratives** : chacune *montre* l'argument d'une hypothèse
(une courbure, une dispersion, une superposition, une saturation) et sa légende explique ce qu'elle
prouve. Le raisonnement s'appuie donc sur trois niveaux — le chiffre, le graphe, et la phrase de
verdict — plutôt que sur une simple affirmation vrai/faux.

**Sommaire**

- [§0 — En bref](#0--en-bref)
- [§1 — L'étoile polaire : ce que cette machine peut et ne peut pas faire](#1--létoile-polaire--ce-que-cette-machine-peut-et-ne-peut-pas-faire)
- [§2 — Registre des hypothèses (le cœur du carnet)](#2--registre-des-hypothèses-le-cœur-du-carnet)
- [§3 — Journal chronologique par phase](#3--journal-chronologique-par-phase)
- [§4 — Doctrine de méthode (ce qu'on a appris sur *comment* travailler)](#4--doctrine-de-méthode-ce-quon-a-appris-sur-comment-travailler)
- [§5 — État courant & prochaines étapes](#5--état-courant--prochaines-étapes)
- [§6 — Représentations & livrables dérivés](#6--représentations--livrables-dérivés-pour-communiquer-le-projet)
- [Annexe A — Inventaire de la librairie `src/mdtools/`](#annexe-a--inventaire-de-la-librairie-srcmdtools)
- [Annexe B — Glossaire des concepts MD rencontrés](#annexe-b--glossaire-des-concepts-md-rencontrés)
- [Annexe C — Environnement & reproductibilité](#annexe-c--environnement--reproductibilité)

---

## §0 — En bref

On est parti de zéro (une molécule d'eau) et on a remonté un pipeline complet jusqu'à un
**verre de sorbitol** entièrement caractérisé, puis jusqu'au **traitement par pression apparié**
(Phase 5, cœur en attente d'exécution). En chemin, la découverte la plus structurante n'est
pas un résultat de simulation mais une **frontière de faisabilité** : sur cette station, la
MD-MLIP est excellente pour la **structure et l'énergétique statiques**, et **structurellement
incapable** de donner des paramètres **dynamiques absolus** (Tg, τα, diffusion). Toute la
stratégie des phases 4+ découle de ce constat : on ne mesure que des grandeurs statiques ou des
**différences appariées** où le bruit s'annule.

**Où on en est, phase par phase :**

| Phase | Sujet | Statut | Résultat-clé |
|---|---|---|---|
| 0 | Setup + sanity check (H₂O sur GPU) | ✅ | Chaîne PyTorch→MACE-OFF→CUDA validée |
| 1 | Molécule seule + optimisation géométrique | ✅ | Paracétamol relaxé, liaisons ±0.017 Å |
| 2 | MD de cristal moléculaire (NVT→NPT) | ✅ | Cristal stable ; densification +1 % à 300 K signalée |
| 2.5 | Barostat rigoureux (MTK) | ✅ | La densification est une **propriété réelle de MACE**, pas un artefact |
| 3 | Melt-quench → verre | ✅ | Verre de sorbitol (416 atomes), pas de cristallisation |
| 3.5 | Échelle de vitesse de trempe + extrapolation Tg | ✅ (négatif honnête) | Extrapolation vers le Tg expérimental **échoue** (bruit) |
| 3e | Dispersion inter-seeds de Tg | ✅ | Bruit **±95 K** mesuré directement (8 seeds) |
| 4 | Boîte à outils d'analyse + caractérisation | ✅ | **20/20** portes de validation ; verre confirmé amorphe |
| 4.5 | Permis de pression (EoS / B₀) | ✅ | B₀ = **11.6 GPa** exact ; V₀ biaisé → cadrage en déformation réduite |
| 5 | Traitement par pression apparié | 🔶 en cours | Sonde : approfondissement **réel**, sature à ~100–150 ps ; cœur (4 paires) à lancer |
| 5b / 6 / 7 | Mobilité / ΔV classique / API instable | ⏳ à venir | — |

---

## §1 — L'étoile polaire : ce que cette machine peut et ne peut pas faire

Tout le projet, à partir de la Phase 3.5, tourne autour d'**un seul fait établi** (recherche
littérature du 2026-07-02, mémoire `dynamic-params-need-classical-or-hpc`) :

> **La MD directe ne couvre que ~5 des ~15 décades** de ralentissement qui séparent le liquide
> du verre (Berthier & Ediger, *Nat. Rev. Phys.* 2022). Le Tg expérimental (τα ≈ 100 s) et la
> dynamique lente du verre sont hors de portée de **toute** MD brute, quel que soit le potentiel
> ou la machine. De plus, MACE-OFF n'est validé (Kovács et al., *JACS* 2024) que pour des
> propriétés **d'équilibre et de structure** — densités, RDF, géométries, énergétique — **jamais**
> pour Tg, τα, viscosité ou diffusion. Débit typique : ~2,5 ns/jour à 1000 atomes, même sur A100.

**Conséquence directrice.** On n'utilise pas la simulation brute pour chercher des paramètres
dynamiques *absolus* (c'est ce qui a produit les ±100 K de bruit en Phase 3.5). On exploite les
deux régimes forts et on évite le faible :

| Régime | Force / faiblesse | Ce qu'on y met |
|---|---|---|
| **Statique / énergétique** (point fort validé de MACE) | énergies, minimisations, densité, structure | e_IS, EoS/B₀, RDF, S(q), Steinhardt, ΔCp |
| **Endpoint / différentiel apparié** (régime fort de la MD) | une *différence* annule les biais communs | Δe_IS, Δρ retenue, Δvolume libre (Phase 5) |
| **Dynamique lente absolue** (régime faible — à éviter) | τα, Tg, fragilité, D absolus | *hors périmètre ; on ne les revendique pas* |

![Carte des capacités : ce que MACE + cette machine peuvent mesurer de façon fiable vs ce qui est hors de portée](figures/phase4/phase4_fig7_capabilities_map.png)

*Figure §1 — La frontière de faisabilité, établie en Phase 4. À gauche, ce que MACE sur
cette station mesure de façon fiable (structure statique, densité, géométrie, volume libre,
énergie du paysage, thermodynamique) ; à droite, ce qui est hors de portée (diffusion, τα, Tg
dynamique, relaxation du verre — temps de relaxation ≫ fenêtre MD). Tout le plan des phases 4+
découle de cette carte.*

**Découplage des potentiels.** MACE reste sur ce pour quoi il est validé ; les phases limitées
par la *dynamique* passeront à un **champ de forces classique** (100–1000× plus rapide, cf.
Phase 6). C'est exactement ce que fait la littérature.

**Les trois phrases à répéter dans chaque rapport** (garde-fou anti-overclaim) :
1. Aucun paramètre dynamique **absolu** n'est revendiqué.
2. Tout nombre est une **différence appariée** ou est étiqueté **exploratoire**.
3. L'artefact de **sur-densification** de MACE est **quantifié et soustrait**, pas ignoré.

---

## §2 — Registre des hypothèses (le cœur du carnet)

Le projet a avancé par hypothèses testées. Voici le registre complet — c'est la réponse directe
à « on a émis pas mal d'hypothèses, on y a répondu ». Détails et chiffres en §3.

| # | Hypothèse posée | Phase | Verdict | Preuve / chiffre |
|---|---|---|---|---|
| H1 | La chaîne PyTorch → MACE-OFF → GPU tourne de bout en bout. | 0 | ✅ **Confirmée** | E(H₂O) = −2081.12 eV sur RTX 4080 SUPER, CUDA visible |
| H2 | MACE-OFF relaxe une molécule pharma à une géométrie correcte. | 1 | ✅ **Confirmée** | Paracétamol : liaisons à ±0.017 Å des références |
| H3 | MACE maintient un cristal moléculaire stable en NVT/NPT. | 2 | ✅ **Confirmée** | Paracétamol form I, 320 atomes, `stable: true` |
| H4 | La densification anormale de +1 % à 300 K est un artefact du barostat Berendsen. | 2.5 | ❌ **Réfutée** | Barostat MTK rigoureux : même densité (1.343) → propriété réelle de MACE |
| H5 | Le « match statique < 0.1 % » du paracétamol est réel. | 4.5 | ❌ **Réfutée** | Relaxation antérieure sous-convergée ; vrai minimum 0 K = **−7.2 %** (sur-densifié) |
| H6 | On peut fabriquer un verre de sorbitol par melt-quench sans qu'il cristallise. | 3 | ✅ **Confirmée** | ρ 1.447 @ 150 K, densification continue, aucune cristallisation |
| H7 | L'énergie-T localise Tg mieux que la densité-T sur petits systèmes. | 3 / 3.5 | 🔶 **Nuancée** | Vrai en bulk (énergie propre), **inversé** sur 416 atomes (énergie trop bruitée) |
| H8 | L'échelle de vitesse de trempe permet d'extrapoler jusqu'au Tg expérimental. | 3.5 | ❌ **Réfutée** | Extrapolation VFT : énergie 366 K (+96), densité 178 K (−92) ; expt 270 K non épinglé |
| H9 | Le bruit ~±100 K sur Tg est réel et intrinsèque (pas un bug). | 3e | ✅ **Confirmée** | 8 seeds : énergie-Tg **341 ± 95 K**, plage 202–482 K |
| H10 | La boîte de 416 atomes est structurellement assez grande. | 3-box | ✅ **Confirmée (pour la structure)** | g(r) plat à 1 dès ~3 Å ; **mais insuffisante pour Tg/dynamique** |
| H11 | La MD-MLIP sur cette station donne des paramètres dynamiques quantitatifs (Tg, τα, D). | 3.5 / lit. | ❌ **Réfutée (mur du domaine)** | ~5 décades sur 15 ; nécessite HPC + classique ou théorie ECNLE |
| H12 | MACE capture la **thermodynamique** de la transition (ΔCp), même s'il rate le Tg absolu. | 3-study | ✅ **Confirmée** | ΔCp = **0.89 ± 0.10 J/g/K** = valeur expérimentale du sorbitol |
| H13 | Il faut ajouter la dispersion D3 à MACE-OFF pour la réponse en pression. | 4.5 | ❌ **Réfutée** | MACE-OFF déjà entraîné sur DFT-D3(BJ) → double comptage ; le vrai risque est le cutoff 5 Å |
| H14 | MACE reproduit le module de compressibilité B₀. | 4.5 | ✅ **Confirmée** | Paracétamol B₀ = **11.6 GPa**, pile sur la référence |
| H15 | Le biais de volume V₀ se transfère d'une chimie à l'autre. | 4.5 | ❌ **Réfutée** | Paracétamol −7 % ≠ sorbitol ~1–3 % ; **B₀ se transfère, pas V₀** → cadrage en déformation réduite |
| H16 | Chaque instrument d'analyse mesure juste (portes « known-answer »). | 4 | ✅ **Confirmée** | **20/20** portes vertes (+1 sur GPU) |
| H17 | Le sorbitol trempé est réellement amorphe. | 4 | ✅ **Confirmée** | Faisceau concordant : q6 bas/large, **8/8** amorphes, g(r)→1, S(q) en halos |
| H18 | La dynamique du verre est mesurable dans la fenêtre MD. | 4 | ❌ **Réfutée** | Même le liquide 500 K ne franchit pas 1/e en 6 ps → D et τα non mesurables |
| H19 | La pression « accélère » la relaxation intrinsèque. | thèse | ❌ **Réfutée (physique)** | ΔV > 0, dTg/dP > 0 → elle *ralentit* le taux ; l'« accélération » est le **chemin procédé** |
| H20 | À T_hold = 350 K, la pression laisse une densification **retenue** sans faire couler le verre. | 5 smoke | ✅ **Confirmée** | +1.66 % retenu à 150 K/P=0, pas d'écoulement → T_hold verrouillé |
| H21 | Sous pression, le verre devient « plus dense mais pas plus profond » (Δe_IS ≈ 0). | 5 smoke→probe | 🔶 **Renversée par la sonde longue** | À 2 ps : oui (Δe_IS +0.55) ; à 100–150 ps : approfondissement **réel** −2.0 meV/atome (excès densité-corrigé) |

---

## §3 — Journal chronologique par phase

### Phase 0 — Setup & sanity check · *2026-06-29*

**Question.** La chaîne logicielle complète (PyTorch CUDA → MACE-OFF → ASE) tourne-t-elle sur
cette machine, et le GPU est-il bien vu depuis WSL2 ?

**Hypothèse (H1).** Le WSL2 sur Windows 11 expose la RTX 4080 SUPER sans installer de driver
Linux, et MACE-OFF calcule une énergie sur GPU.

**Méthode.** Env conda `md` (Python 3.11) via Miniforge dans WSL2 Ubuntu 24.04 ; PyTorch
`2.12.1+cu130` (le wheel `cu128` a été retiré en 2.12 → utiliser **`cu130`**), `mace-torch
0.3.16`, `ase 3.29.0`. Test : énergie + forces d'une molécule d'eau, MACE-OFF medium, `float32`,
`device="cuda"`. Script [scripts/phase0_sanity_check.py](scripts/phase0_sanity_check.py).

**Résultat.**
- **E(H₂O) = −2081.116 eV**, |F|ₘₐₓ = 0.647 eV/Å.
- Chargement du modèle 2.32 s, inférence 0.84 s.
- GPU : RTX 4080 SUPER, 15.99 Go totaux / 14.68 Go libres, compute capability 8.9, CUDA 13.0 vu par torch.

**Verdict.** ✅ Chaîne validée de bout en bout. *Concept MD introduit : un potentiel interatomique
renvoie l'énergie et les forces d'une configuration d'atomes ; c'est le moteur de toute la MD.*

**Fichiers.** [runs/phase0/phase0_result.json](runs/phase0/phase0_result.json).
**Note d'opération** (mémoire `wsl2-md-env-operations`) : piloter WSL2 via l'outil Bash + heredoc
sur stdin (PowerShell mange les guillemets) ; `conda activate` exige de sourcer
`conda.sh` d'abord en shell non-interactif.

---

### Phase 1 — Molécule seule + optimisation géométrique · *2026-06-30*

**Question.** MACE-OFF relaxe-t-il une vraie molécule pharma vers une géométrie chimiquement
correcte ?

**Hypothèse (H2).** Partant d'une conformation grossière (RDKit), la minimisation MACE retrouve
des longueurs de liaison réalistes.

**Méthode.** Paracétamol `CC(=O)Nc1ccc(O)cc1` (C8H9NO2, 20 atomes) construit depuis SMILES via
RDKit (embed + pré-nettoyage MMFF), puis relaxation **BFGS** en `float64` jusqu'à `fmax < 0.01
eV/Å`. *Concept : l'optimisation géométrique est une descente sur la surface d'énergie
potentielle (PES) vers le minimum local le plus proche — pas de temps, pas de température.*
Script [scripts/phase1_geometry_opt.py](scripts/phase1_geometry_opt.py).

**Résultat.**
- Convergence en **29 pas / 2.93 s**, `fmax` final 0.0095 eV/Å.
- Baisse d'énergie 0.076 eV ; RMSD vs géométrie de départ 0.0267 Å.
- Liaisons vs référence : écart max **0.0165 Å** (C=O carbonyle), toutes les autres < 0.014 Å.

**Verdict.** ✅ Géométrie moléculaire correcte. `float64` choisi ici pour une géométrie
propre (pas de contrainte VRAM sur 20 atomes).

**Fichiers.** [runs/phase1/paracetamol_phase1_result.json](runs/phase1/paracetamol_phase1_result.json),
`runs/phase1/paracetamol_relaxed.xyz`.

---

### Phase 2 — MD de cristal moléculaire · *2026-06-30*

**Question.** MACE maintient-il un vrai cristal moléculaire stable sous MD à 300 K, en NVT
puis NPT ? Première rencontre avec les ensembles / thermostat / barostat.

**Hypothèse (H3).** Le réseau cristallin du paracétamol form I reste stable ; la densité 300 K
ne s'éloigne pas beaucoup de la valeur cristallographique.

**Méthode.** [structures/paracetamol_form1_COD2007205.cif](structures/paracetamol_form1_COD2007205.cif)
(150 K, ρ = 1.3227 g/cm³), supercell **2×2×1 = 320 atomes** (choisi pour satisfaire l'image
minimale au cutoff MACE de 5 Å). `float32`, pas 1.0 fs. **NVT** (Langevin) 3000 pas puis **NPT**
(Berendsen) 5000 pas, T = 300 K, P = 1 bar.
*Concepts : **NVT** = nombre d'atomes, volume, température fixés (thermostat) ; **NPT** = pression
fixée à la place du volume (barostat, la boîte respire). Le **thermostat** (Langevin) injecte/retire
de l'énergie pour tenir T ; le **barostat** (Berendsen) ajuste le volume pour tenir P.*
Script [scripts/phase2_crystal_md.py](scripts/phase2_crystal_md.py).

**Résultat.**
- `stable: true`. NVT T = 289.8 ± 11.1 K ; NPT T = 300.5 ± 8.4 K.
- **Densité NPT = 1.3363 ± 0.0017 g/cm³**, soit **+1.07 %** vs la valeur CIF.
- Débit : NVT 55 ms/pas, NPT 112 ms/pas.

**Verdict.** ✅ Cristal stable — **mais** anomalie signalée : le cristal *se densifie en chauffant*
(1.336 à 300 K > 1.3225 au minimum 0 K), l'inverse de la dilatation thermique attendue (expt 300 K
≈ 1.293). On a d'abord soupçonné le barostat → Phase 2.5.

![Séries temporelles T(t) et densité(t) : température tenue à 300 K, densité qui saute au-dessus de la valeur CIF dès le passage en NPT](figures/phase2/phase2_paracetamol_TPV.png)

*Figure P2 — En haut, la température : le pic à 573 K à t=0 est l'amorçage des vitesses à 2×T,
puis le thermostat la tient à 300 K (stabilité thermique = cristal non fondu). En bas, la densité :
plate à la valeur CIF (1.3227) pendant tout le NVT (volume figé), elle **grimpe à ~1.336 dès que le
NPT laisse la boîte respirer** (ligne rouge = frontière NVT|NPT à 3 ps). C'est la densification
anormale de +1 % — visible ici comme une marche nette, ce qui a motivé la Phase 2.5.*

**Fichiers.** [runs/phase2/phase2_result.json](runs/phase2/phase2_result.json),
[runs/phase2/phase2_series.csv](runs/phase2/phase2_series.csv) (série T/P/V/ρ).

---

### Phase 2.5 — Barostat rigoureux (MTK) : l'anomalie est-elle un artefact ? · *2026-06-30*

**Question.** La densification anormale de +1 % à 300 K vient-elle du barostat approximatif de
Berendsen, ou de MACE lui-même ?

**Hypothèse (H4).** C'est un artefact de Berendsen (barostat non rigoureux, fluctuations mal
échantillonnées).

**Méthode.** Rejeu avec le barostat **Martyna–Tobias–Klein** (Nose-Hoover chains, isotrope,
`ase.md.nose_hoover_chain.IsotropicMTKNPT`) — l'ensemble isotherme-isobare *rigoureux*. Mêmes
320 atomes, `float32`. Script [scripts/phase2p5_npt_mtk.py](scripts/phase2p5_npt_mtk.py). On a
aussi vérifié en amont que le calcul de pression inclut bien le terme cinétique (idéal-gaz) :
au niveau maille-expt/300 K, viriel = −4448 bar, cinétique = +4187 bar, total = −261 bar → un
barostat correct *doit* comprimer.

**Résultat.**
- Densité MTK finale **1.3430**, moyenne 1.335 ± 0.024 — **identique à Berendsen (1.336)**.
- MTK montre de grandes oscillations de volume soutenues (1.29–1.38, période ~1 ps) = vraies
  fluctuations + « ringing » sous-amorti ; Berendsen les écrase artificiellement.

**Verdict.** ❌ Hypothèse H4 réfutée. La densification de ~1 % (et le ~3 % de surestimation vs
expt) est une **propriété réelle du modèle MACE**, pas un artefact de barostat. *Leçon retenue,
directement pertinente pour la thèse (traitement pression/thermique) : les MLIP-fondation
reproduisent superbement la structure statique mais peuvent se tromper sur les propriétés
anharmoniques/à température finie (dilatation thermique).* Guidance : `run_npt_mtk` pour la
production amorphe, Berendsen seulement pour l'équilibrage rapide, jamais pour des grandeurs
issues des fluctuations.

![Densité MTK vs le temps, oscillant autour de la même valeur que Berendsen, au-dessus du minimum 0 K et de l'expérience 300 K](figures/phase2/phase2p5_mtk_density.png)

*Figure P2.5 — Le barostat rigoureux (MTK) oscille (vraies fluctuations, ~1 ps de période) autour
d'une densité moyenne **au niveau de Berendsen** (pointillé rouge, 1.336) et **nettement au-dessus**
du minimum 0 K de MACE (pointillé vert, 1.3225) comme de l'expérience à 300 K (pointillé bleu,
1.293). Deux barostats aux natures très différentes donnent la même densité surélevée → l'anomalie
est dans **le potentiel**, pas dans le barostat. C'est l'argument visuel qui réfute H4.*

**Fichiers.** [runs/phase2p5/phase2p5_result.json](runs/phase2p5/phase2p5_result.json).

> **Post-scriptum (correction 2026-07-02).** La formule « MACE reproduit la densité statique à
> < 0.1 % » traînait dans les notes de Phase 2. La Phase 4.5 a montré qu'elle venait d'une
> **relaxation sous-convergée** (le 1.3225 ≈ la valeur de départ CIF = signature d'une relaxation
> à cellule variable **bloquée**). Au vrai minimum 0 K bien convergé, MACE **sur-densifie de
> −7.2 %** (voir Phase 4.5, hypothèse H5). Le nombre juste à retenir : **~7 % sur-dense**.

---

### Phase 3 — Melt-quench → solide amorphe · *2026-06-30*

**Question.** Peut-on vitrifier un solide pharma par la voie canonique fondre → tremper vite,
sans qu'il cristallise ? C'est le cœur du projet.

**Hypothèse (H6).** Un bon glass-former (sorbitol) chauffé à l'état liquide puis refroidi
rapidement forme un verre stable dans la fenêtre MD.

**Méthode.** Sorbitol (D-glucitol, C6H14O6, polyol pharma, bien meilleur glass-former que le
paracétamol qui cristallise). Pipeline (tout réutilisable dans `src/mdtools`) :
1. **Construire** : RDKit → 1 molécule ; **Packmol** empile **16 copies = 416 atomes** dans une
   boîte cubique ~16 Å (> 2× le cutoff MACE). *(Taille choisie pour tenir dans 16 Go et rester
   au point optimal wall-clock.)*
2. **Fondre + équilibrer** : pré-relaxation FIRE → NVT puis NPT (Berendsen) à **500 K**. Le pack
   dilué se compacte *lentement* (polyol visqueux) → il a fallu ~6 ps de NPT supplémentaires
   avant que la densité plafonne (**toujours vérifier le plateau de densité avant de tremper**).
3. **Tremper** : `md.run_quench`, NPT par paliers **500 → 150 K, dT = 10 K, 40 K/ps**, pas 0.5 fs,
   en enregistrant densité et énergie potentielle à chaque T.

**Résultat.**
- Verre formé : liquide équilibré ρ ≈ 1.33 g/cm³ @ 500 K → **verre ρ ≈ 1.447 g/cm³ @ 150 K**,
  densification continue, **aucune cristallisation**.
- **Tg (énergie-T) = 291 K**, **Tg (densité-T) = 362 K** pour cette trempe unique à 40 K/ps.

![Deux panneaux : densité vs T (kink à ~362 K) et énergie potentielle vs T (kink plus bas), en refroidissant de 500 à 150 K](figures/phase3/phase3b_sorbitol_quench_Tg.png)

*Figure P3 — La trempe (axe T lu de 500 → 150 K, gauche→droite). À **gauche**, la densité monte
continûment sans le saut brutal qu'aurait une cristallisation → c'est bien une **vitrification**.
Le changement de pente (intersection des deux droites, pointillé vertical) localise Tg ≈ 362 K par
la densité. À **droite**, l'énergie potentielle décroît de façon quasi-linéaire ; son kink tombe
plus bas (~291 K). **Le fait que les deux observables ne s'accordent pas** (362 vs 291 K sur une
seule trempe) est déjà le symptôme qui déclenchera les Phases 3.5 et 3e.*

![Animation OVITO du melt-quench du sorbitol : ball-and-stick avec liaisons, ombres, boîte périodique 3D, densité qui monte de la fusion à la trempe](figures/animations/sorbitol_melt_quench_ovito.gif)

*Animation P3 (rendu OVITO, ray-tracing Tachyon) — Le pipeline en mouvement (aide visuelle, rien
n'est mesuré ici). 16 molécules de sorbitol (C gris, O rouge, H blanc), **liaisons chimiques
explicites**, occlusion ambiante + ombres, et la boîte périodique dessinée en 3D. On suit le titre :
le pack dilué se compacte en liquide à 500 K, puis la trempe 500 → 150 K densifie et **fige** le
mouvement jusqu'au verre — et **la boîte rétrécit visiblement** (ρ passe de ~1.20 à ~1.47), avant
une **vue tournante 360°** du verre final. Rendu **entièrement paramétrable** (caméra, épaisseur de
boîte, H visibles/masqués, résolution, orbite, moteur…) par
[analysis/make_melt_quench_video.py](analysis/make_melt_quench_video.py) — options détaillées dans
[analysis/VIDEO_OPTIONS.md](analysis/VIDEO_OPTIONS.md). **Version MP4 haute qualité (avec pause /
défilement image par image)** : [figures/animations/sorbitol_melt_quench_ovito.mp4](figures/animations/sorbitol_melt_quench_ovito.mp4).
Version 2D « rapide » via ASE : [figures/animations/sorbitol_melt_quench.gif](figures/animations/sorbitol_melt_quench.gif).*

**Verdict.** ✅ Verre obtenu. Deux enseignements posés ici :
- *(H7)* l'estimation de Tg par la **courbe énergie-T** est plus propre que par densité-T en
  bulk (mais cette leçon s'inversera sur 416 atomes, cf. Phase 3.5).
- Le Tg MD est **surélevé** vs l'expérience (expt sorbitol ≈ 270 K) à cause du taux de trempe
  démesuré (~K/ps vs K/s en labo). *Caveat systématique : toujours annoncer la vitesse de trempe.*

**Fichiers.** [runs/phase3/sorbitol_phase3b_result.json](runs/phase3/sorbitol_phase3b_result.json),
`runs/phase3/sorbitol_glass_150K.xyz`.

**Vérification taille de boîte** (mémoire `phase3-box-size-rdf`, 2026-07-01, CPU pur) : g(r)
tous-atomes depuis les trajectoires. Le g(r) atteint 1 et reste plat de ~3 Å jusqu'à L/2 (queue
liquide : g moyen 0.995 ± 0.003). → **la boîte est structurellement suffisante** (416 atomes).
Caveat conservé : *big-enough-for-g(r) ≠ big-enough-for-Tg* — la dynamique reste sous-dimensionnée.

![g(r) du sorbitol liquide et verre : pics intramoléculaires sous 1.6 Å, puis retour à 1 et plat dès ~3 Å jusqu'à L/2](figures/phase3/phase3_rdf_boxsize.png)

*Figure P3-box — Le g(r) (liquide 500 K en rouge, verre 150 K en bleu). Les grands pics sous
~1.6 Å sont les liaisons chimiques internes ; au-delà, la courbe **retombe à 1 et reste plate dès
~3 Å**, bien avant la limite d'image minimale L/2 ≈ 7.5 Å (pointillé). Concrètement : au-delà de
~3 Å le verre « ressemble à un gaz » (aucune corrélation), donc ajouter des molécules ne changerait
ni le g(r) ni la thermodynamique → 416 atomes suffit **pour la structure**. Ce même retour à 1 sans
pic lointain confirme aussi le caractère amorphe.*

---

### Phase 3.5 — Échelle de vitesse de trempe + extrapolation Tg · *2026-07-01*

**Question.** En trempant à plusieurs vitesses, peut-on ajuster Tg(vitesse) et **extrapoler**
jusqu'à la vitesse expérimentale (~10 K/min) pour retrouver le Tg réel ?

**Hypothèse (H8).** Tg décroît linéairement avec log(vitesse) ; une extrapolation VFT pointe le
Tg expérimental (~270 K).

**Méthode.** Même liquide, trempes à **200, 100, 50, 20, 10, 5 K/ps**. Extraction de Tg par
intersection des droites liquide/verre ([src/mdtools/tg.py](src/mdtools/tg.py), `estimate_tg`
durci avec bornes + contraste de pente), puis fits log-linéaire et VFT-saturation. Scripts
[scripts/phase3c_quench_ladder.py](scripts/phase3c_quench_ladder.py) (l'échelle) et
[scripts/phase3d_fit_tg_rate.py](scripts/phase3d_fit_tg_rate.py) (ré-extraction offline, sans GPU).

**Résultat.**
- **Vitesses rapides (≥ 50 K/ps) exclues** : palier par T < 0.3 ps → le thermostat ne tient même
  pas la consigne (T dépasse), Tg saute de façon non-physique (452 → 292 K entre voisins). Seul le
  **sous-ensemble lent 20/10/5 K/ps** (paliers 0.5–2 ps) donne des kinks propres.
- Sous-ensemble fiable : énergie-Tg **404 / 380 / 375 K**, pente **~49.7 K/décade**, R² 0.886.
- **Extrapolation → échec** : énergie-VFT **366 K** (+96 vs expt), densité-VFT **178 K** (−92).
  Le 270 K expérimental tombe *entre* les deux observables, non épinglé. Les extrapolations
  linéaires sont non-physiques (Tg < 0 K).
- *Contre-preuve interne* : la trempe indépendante de Phase 3b (40 K/ps) ré-extraite avec le
  même estimateur donne énergie-Tg **291 K** — hors de la tendance de l'échelle de ~113 K.

![Tg vs log10(vitesse) : points MD à droite, fits VFT extrapolés à la vitesse expérimentale ; les deux étoiles encadrent le 270 K sans le toucher](figures/phase3/phase3d_sorbitol_tg_vs_rate.png)

*Figure P3.5 — L'argument de l'échec d'extrapolation. Points MD à droite (vitesses rapides,
log₁₀ ≈ 0.7–2.3) ; les courbes VFT sont prolongées sur ~15 décades jusqu'à la vitesse
expérimentale (~10 K/min, tout à gauche). Les deux étoiles d'extrapolation **encadrent** le Tg
expérimental (ligne verte, 270 K) sans l'épingler : **énergie-VFT à 366 K (+96), densité-VFT à
178 K (−92)**. Deux observables du même run pointent de part et d'autre de la vérité → la vitesse
seule ne suffit pas à retrouver le Tg réel. On voit aussi la dispersion brute (un point énergie
tombe à ~191 K, très en dessous de ses voisins).*

**Verdict.** ❌ Hypothèse H8 réfutée. *Cause dominante : le **BRUIT** (taille finie + seed unique
+ ajustement de kink fragile à deux droites), pas la fenêtre de vitesse.* Le vrai remède
(système plus gros + moyenne sur seeds + Tg dynamique via τα) = **HPC**, pas cette station.

**Note inversion de leçon** : *ici, la courbe densité-T a un kink plus propre que l'énergie-T*
(l'inverse de la Phase 3 bulk) — sur 416 atomes la courbe enthalpique est quasi-linéaire/bruitée,
donc l'intersection à deux droites est instable (a même donné un absurde 972 K). `estimate_tg` a
été durci pour renvoyer `None` plutôt que du bruit.

**Bug latent corrigé** : `run_quench` avait `if traj:` — faux sur un `TrajectoryWriter` vide
(len == 0) → les trajectoires de trempe étaient écrites en fichiers 0-octet. Corrigé en
`if traj is not None:`.

**Fichiers.** [runs/phase3c/sorbitol_ladder.json](runs/phase3c/sorbitol_ladder.json),
[runs/phase3c/sorbitol_tg_extrapolation.json](runs/phase3c/sorbitol_tg_extrapolation.json),
figures [figures/phase3/phase3d_sorbitol_tg_vs_rate.png](figures/phase3/phase3d_sorbitol_tg_vs_rate.png),
[figures/phase3/phase3c_sorbitol_energy_curves.png](figures/phase3/phase3c_sorbitol_energy_curves.png).

---

### Phase 3e — Mesure directe du bruit de Tg (dispersion inter-seeds) · *2026-07-02*

**Question.** Le ~±100 K de bruit sur Tg inféré en Phase 3.5 est-il réel, et de combien
exactement ?

**Hypothèse (H9).** Le bruit vient de la taille finie + seed unique ; en refaisant la *même*
trempe avec des graines RNG différentes (donc des vitesses initiales différentes), Tg se disperse
largement mais la **moyenne** reste sensée.

**Méthode.** [scripts/phase3e_seed_scatter.py](scripts/phase3e_seed_scatter.py) : **8 nouvelles
graines à 20 K/ps** (+ la r20 de l'échelle = 9 trempes indépendantes, identiques sauf le seed).

**Résultat.**
- **Énergie-Tg = 341 ± 95 K** (std), **densité-Tg = 301 ± 70 K**, plage 202–482 K.
- Une **seule** trempe de 416 atomes peut donner Tg **n'importe où entre 200 et 480 K**.
- Contraste décisif, sur les *mêmes* 9 trempes : **la densité du verre est reproductible à 1.5 %
  pendant que Tg se disperse de ~30 %**.

![Tg de 8 trempes identiques sauf le seed : points dispersés de 200 à 482 K, bande = ±1σ autour de la moyenne ~341 K](figures/phase3/phase3e_sorbitol_seed_scatter.png)

*Figure P3e — La mesure directe du bruit. Chaque colonne est **une trempe identique, seule la
graine RNG (donc les vitesses initiales) change**. Le Tg-énergie (points pleins) s'éparpille de
202 à 482 K ; la bande ombrée est ±1σ (±95 K) autour de la moyenne (ligne pointillée, ~341 K).
Autrement dit, **un seul run pris au hasard peut atterrir n'importe où dans 200–480 K** — c'est
pourquoi un Tg absolu tiré d'une trempe unique n'a aucun sens ici, alors que la moyenne, elle, est
sensée. C'est l'image qui transforme le « ±100 K inféré » de la Phase 3.5 en fait mesuré.*

**Verdict.** ✅ Hypothèse H9 confirmée, et quantifiée. La moyenne sur seeds (SEM ±25–30 K,
~310–350 K) est *sensée* (surélevée vs expt 270 K, comme attendu du taux) : **le Tg MD n'est pas
faux, il a juste besoin d'une moyenne sur seeds**. Cause racine : 16 molécules ne peuvent pas
échantillonner la transition coopérative. Cohérent avec la littérature (JCTC 2025 : IC95 ~55–60 K
par run, ∝ 1/√N ; il faut ≥ 10 répliques pour un IC < 20 K).

**Fichiers.** [runs/phase3e/sorbitol_seed_scatter.json](runs/phase3e/sorbitol_seed_scatter.json).

**En parallèle — ce que MD *réussit* bien** (étude `analysis/phase3_study.py`, hypothèse H12) :
- **ΔCp = 0.89 ± 0.10 J/g/K** (161 ± 14 J/mol/K) — *égale la valeur expérimentale du sorbitol
  (~0.9–1.0)*. *Leçon : MD borde la **thermodynamique** de la transition (ΔCp = différence de deux
  pentes bien échantillonnées → le bruit s'annule) même quand il rate le Tg absolu (intersection
  fragile + artefact cinétique → bruit amplifié).*
- Énergie potentielle du verre vs vitesse : parfaitement monotone (refroidir plus lentement →
  verre plus profond/stable) — c'est **le phénomène même de la thèse** (la pression est une autre
  voie vers des états plus profonds/denses).

![Quatre panneaux : verre plus profond/plus dense en refroidissant lentement, sous-équilibration aux vitesses rapides, et saut de Cp liquide>verre](figures/phase3/phase3_study_derived.png)

*Figure P3-study — Les tendances robustes de l'échelle de trempe, là où MD réussit (à opposer au
Tg bruité). **Haut-gauche/droite** : refroidir plus lentement donne un verre plus profond (énergie
plus basse) et plus dense — monotone, c'est le phénomène-cible de la thèse. **Bas-gauche** : la
preuve de sous-équilibration — l'écart moyen |T_mesuré − T_consigne| explose aux vitesses rapides
(points rouges), ce qui **justifie leur exclusion** en Phase 3.5. **Bas-droite** : le saut de
capacité calorifique — la pente dE/dT du liquide (rouge) est au-dessus de celle du verre (vert) ;
leur différence est ΔCp = **0.89 ± 0.10 J/g/K**, égale à l'expérience. Une **différence** de deux
pentes bien échantillonnées → le bruit s'annule, contrairement à l'intersection fragile du Tg.*

---

### Phase 4 — Boîte à outils d'analyse + caractérisation · *2026-07-02*

**Question.** Sait-on *mesurer* correctement une structure amorphe ? Et le verre de sorbitol
est-il vraiment amorphe ?

**Hypothèses.** *(H16)* Chaque instrument d'analyse peut d'abord retrouver une réponse connue.
*(H17)* Le sorbitol trempé est amorphe. *(H18)* La dynamique du verre est-elle mesurable en MD ?

**Méthode.** Deux scripts. [scripts/phase4_validate.py](scripts/phase4_validate.py) : les
**portes de validation** — chaque outil prouvé sur un cas dont on connaît d'avance la réponse
(un cristal FCC parfait doit donner q6 = 0.575, une marche aléatoire de D connu doit être
retrouvée, etc.). [scripts/phase4_characterize.py](scripts/phase4_characterize.py) : l'usage réel
sur **8 verres indépendants** (statique, ~150 K) et sur le liquide à 500 K (dynamique).
*Concepts : **g(r)** = probabilité de trouver un voisin à distance r (retour à 1 = pas d'ordre à
longue distance = amorphe) ; **S(q)** = transformée de Fourier de g(r), c.-à-d. ce que voit un
diffractomètre ; **q6 de Steinhardt** = symétrie de la cage des voisins (élevé/resserré = cristal,
bas/large = verre) ; **e_IS** = énergie de la « structure inhérente », le minimum de PES sous une
configuration, débarrassé de l'agitation thermique.*

**Résultat.**
- **Portes : 20/20 vertes** (+1 sur GPU). Exemples : Steinhardt FCC q6 = 0.5745 (attendu 0.575) ;
  D d'une marche aléatoire retrouvé à 6 % ; SEM par block-averaging gonfle bien (×4.3 sur AR(1)) ;
  KWW retrouve (τ = 5.0, β = 0.6) exactement ; ΔCp ré-extrait à 0.886 ± 0.096 ; e_IS FIRE↔LBFGS
  d'accord à 0.001 meV/atome, écart float32↔float64 = 0.94 meV/atome.
- **Verre (8 seeds, ~150 K)** : densité **1.488 ± 0.009 g/cm³** ; **8/8 amorphes** ; q6 = 0.319,
  q4 = 0.213 ; **O···O = 2.842 ± 0.006 Å** (= valeur expérimentale) ; **4.97 H-bonds/molécule** ;
  premier pic g(r)-COM 6.11 Å ; e_IS = **−721.015 eV/atome** (SEM 0.29 meV/atome).
- **Sur-densification confirmée** : le verre est *au niveau du cristal* (~1.49) alors qu'un verre
  relaxé devrait être 2–4 % en dessous → contrôle #1 à surveiller en Phase 5.
- **Dynamique (liquide 500 K, 6 ps)** : MSD n'atteint que 0.68 Å² à 3 ps (√ ≈ 0.8 Å ≪ ~6 Å au
  voisin) → piégé en cage → **D non mesurable** ; Fs plafonne à 0.881 et Q à 0.786, **ne
  franchissent jamais 1/e** → **τα non mesurable**.

![Tableau de bord des 20 portes de validation, toutes vertes, groupées par famille d'instrument](figures/phase4/phase4_fig1_validation_scorecard.png)

*Figure P4-1 (H16) — Le tableau de bord des validations. Chaque instrument a d'abord dû retrouver
un nombre connu d'avance (un cristal FCC parfait → q6 = 0.575 ; un D de marche aléatoire → à 6 % ;
KWW → τ=5.0, β=0.6 exactement…). **20/20 vertes** : tant que ce n'est pas tout vert, aucun outil ne
sert à une conclusion.*

![Distributions de q6 de Steinhardt : pic net et élevé pour le cristal, distribution large et basse pour le verre](figures/phase4/phase4_fig4_steinhardt_discriminator.png)

*Figure P4-4 (H17) — Le discriminateur cristal/verre. q6 mesure la symétrie de la cage des voisins
de chaque molécule. Un cristal : q6 **élevé et resserré** (toutes les cages identiques). Le verre
de sorbitol : q6 **bas et large** (0.32 ± 0.07, chaque cage différente). **8/8 verres classés
amorphes.** (g(r) qui retombe à 1 et S(q) en halos larges — figures liées ci-dessous — pointent la
même conclusion.)*

![Densité du verre MACE au niveau du cristal, alors qu'un verre relaxé devrait être 2-4 % en dessous](figures/phase4/phase4_fig5_density_overdensification.png)

*Figure P4-5 (sur-densification, contrôle #1 de P5) — La densité obtenue (1.488 g/cm³) est **au
niveau du cristal** (~1.49), alors qu'un verre relaxé devrait tomber 2–4 % en dessous (bande verte).
C'est le biais de MACE déjà vu en Phase 2. La dispersion inter-seeds (±1.8 %) est le bruit de taille
finie → on moyenne sur 8 verres. **C'est l'artefact que la Phase 5 devra quantifier et soustraire.***

![MSD qui plafonne et corrélateurs Fs/Q qui ne franchissent jamais le seuil 1/e sur le liquide 500 K](figures/phase4/phase4_fig6_dynamics_frozen.png)

*Figure P4-6 (H18) — Pourquoi la dynamique est inaccessible. Sur le **liquide à 500 K** (bien
au-dessus de Tg), en 6 ps : à gauche le MSD plafonne (molécule piégée en cage, la pente-1 diffusive
n'est jamais atteinte → D non mesurable) ; à droite les corrélateurs Fs et Q **ne franchissent
jamais le seuil 1/e** (la relaxation α n'a pas lieu → τα non mesurable). Si même le liquide ne
relaxe pas, le verre à 150 K est totalement figé. **Ce n'est pas un échec de script, c'est le
résultat de l'étude de faisabilité** — et il dicte que la Phase 5 vise le statique.*

**Verdict.**
- ✅ *(H16)* Instruments fiables — **tant que ce n'est pas tout vert, aucun instrument ne sert à
  une conclusion.**
- ✅ *(H17)* C'est bien un verre (faisceau concordant).
- ❌ *(H18)* **La dynamique quantitative est inaccessible** : si même le liquide ne relaxe pas en
  6 ps, le verre à 150 K est totalement figé à l'échelle MD. *Ce n'est pas un échec du script,
  c'est le résultat de l'étude de faisabilité* → la Phase 5 visera des observables **statiques**
  sous pression.

**Fichiers.** [runs/phase4/validation_report.json](runs/phase4/validation_report.json),
[runs/phase4/characterization.json](runs/phase4/characterization.json),
doc [analysis/PHASE4_FIGURES.md](analysis/PHASE4_FIGURES.md). Voir aussi
[figures/phase4/phase4_fig2_gr_annotated.png](figures/phase4/phase4_fig2_gr_annotated.png) (g(r) commenté) et
[figures/phase4/phase4_fig3_sq_finite_size.png](figures/phase4/phase4_fig3_sq_finite_size.png) (S(q) + angle mort).

---

### Phase 4.5 — Le « permis de pression » (EoS / module B₀) · *2026-07-02*

**Question.** Avant de comprimer quoi que ce soit, MACE-OFF reproduit-il correctement la
**réponse en pression** (module de compressibilité B₀) d'un cristal moléculaire ? Jusqu'à quelle
pression peut-on lui faire confiance ?

**Hypothèses.** *(H13)* Faut-il ajouter la dispersion D3 ? *(H14)* MACE reproduit-il B₀ ?
*(H15)* Le biais V₀ se transfère-t-il du paracétamol au sorbitol ?

**Méthode.** Courbe E–V / P–V à 0 K du **paracétamol form I** (vérité-terrain), compression froide
avec relaxation anisotrope (`FrechetCellFilter`), fit **Birch–Murnaghan** et **Vinet** sur ~−5 % à
+15 % de déformation (~0 à 2.6 GPa), `float64` (obligatoire : le float32 corrompt la courbure faible
qu'*est* B₀). Test de résidu signé pour attraper le piège d'annulation dispersion-vs-ramollissement.
[src/mdtools/eos.py](src/mdtools/eos.py) + [scripts/phase4p5_eos_permit.py](scripts/phase4p5_eos_permit.py).
Puis V₀ du **sorbitol** réel ([scripts/phase4p5_sorbitol_v0.py](scripts/phase4p5_sorbitol_v0.py)).

**Résultat.**
- **B₀ = 11.59 GPa (BM3) / 11.65 GPa (Vinet)** — **pile sur la référence 11.6 GPa** (bande
  10–12). E(V) convexe, pas d'annulation de résidu, B₀′ ≈ 8.
- **MAIS V₀ = −7.2 %** (sur-densification) : le permis **échoue sur V₀, pas sur B₀**. Cause = le
  **cutoff court de 5 Å** de MACE-OFF medium (cohérent avec sa sur-densification de ~20 % de l'eau
  à 5 Å, ramenée à ~2 % à 6 Å).
- **Sorbitol V₀** (γ-D-sorbitol, 936 atomes, `float32` car float64 sature les 16 Go) : **dV = −5.1 %
  vs la maille à température ambiante**, soit **~1–3 % de biais MACE** après soustraction de ~2–4 %
  de contraction thermique. **Le −7 % du paracétamol NE se transfère PAS** ; le sorbitol est bien
  plus doux.
- Ordre verre/cristal correct dans le référentiel MACE : ρ verre 1.488 < ρ cristal 1.571 (l'ancien
  drapeau « verre = densité cristal expt » était un artefact de comparaison à travers l'écart
  thermique).

**Verdict.**
- ❌ *(H13)* **Ne PAS ajouter D3** : MACE-OFF23 est entraîné sur DFT-wB97M-**D3(BJ)** → la dispersion
  est déjà dans le modèle ; un D3 externe **double-compte**. L'« Option D3 » du plan initial était
  fausse. Le vrai levier en cas d'échec = passer à la variante **6 Å**, pas ajouter D3.
- ✅ *(H14)* B₀ excellent : **MACE a la *courbure* juste, la *position du minimum* fausse.**
- ❌ *(H15)* V₀ ne se transfère pas, **mais B₀/compressibilité si**. → **Résolution du permis** :
  cadrer la Phase 5 en **déformation réduite relative au V₀ du potentiel lui-même** (jamais en
  volume absolu), s'appuyer sur le B₀ validé pour la réponse en pression, et le biais V₀ doux du
  sorbitol devient inoffensif. Variante 6 Å **non nécessaire** pour un différentiel.
- Plafond de pression pour la Phase 5 : ladder plafonné à **2.0 GPa** (réponse en pression
  échantillonnée jusqu'à ~2.6 GPa ; anisotropie/transition I→II au-delà).

![Deux panneaux : A. même courbure mais minimum décalé de -7,2 % ; B. en déformation réduite V/V0, les deux courbes de pression se superposent](figures/phase4/phase45_fig1_raideur_volume.png)

*Figure P4.5 — L'argument central du permis, et sa résolution. **Panneau A** : la courbe E–V de
MACE (rouge) a **exactement la même largeur de puits** que la référence (vert) — donc le même B₀
(11.6 GPa, la *courbure*) — mais son minimum est décalé de −7.2 % vers les petits volumes (V₀ trop
dense, la *position*). MACE a la bonne raideur, le mauvais volume. **Panneau B** : dès qu'on
exprime tout en **déformation réduite V/V₀** (chaque courbe ramenée à son propre minimum), la
réponse en pression de MACE se superpose à la référence. **C'est exactement l'astuce de la Phase 5**
— ne jamais parler de volume absolu, seulement de V/V₀ → le biais V₀ s'annule et le B₀ validé pilote.*

![Courbe EoS brute du paracétamol : E(V), P(V) vs référence, et résidu signé](figures/phase4/phase4p5_eos_permit.png)

*Figure P4.5-bis — Les données brutes de l'EoS (paracétamol, 320 atomes, float64). E(V) convexe et
propre (gauche), P(V) qui suit la référence B₀=11.6 (milieu), résidu signé sub-0.16 GPa (droite).
Le titre « FAIL » rappelle que le permis échoue sur **V₀**, pas sur B₀ — d'où le cadrage en
déformation réduite plutôt qu'un abandon.*

**Note (garde-fou méthodo).** Un B₀ à 0 K « froid » devrait se situer **haut** dans la bande vs la
valeur expérimentale à 300 K ; un B₀ dead-center ou bas serait un signal de ramollissement du PES.
Le test de résidu **intra-branche signé** (pas un simple match ponctuel) attrape l'annulation
dispersion↔ramollissement.

**Fichiers.** [runs/phase4p5/eos_permit.json](runs/phase4p5/eos_permit.json),
[runs/phase4p5/sorbitol_v0.json](runs/phase4p5/sorbitol_v0.json).

---

### Phase 5 — Traitement par pression apparié · *smoke + sonde 2026-07-02 → 03 · cœur en attente*

**Question (pièce maîtresse, lecture prioritaire de la thèse).** Comprimer un verre de sorbitol →
le maintenir juste sous Tg → décomprimer à P=0 → rééquilibrer l'amène-t-il dans un état **plus
dense, à e_IS plus basse, à volume libre plus faible, qui *persiste* après décompression** — plus
profond qu'une branche référence restée à P=0 le **même temps MD**, à **même seed** ?

**Cadre anti-overclaim (H19).** À P=0 près de Tg, la MD ne produit **quasiment aucun
vieillissement** (mur des ~15 décades) → on **ne compare pas** vieillissement-pression vs
vieillissement-thermique à armes égales. Formulation autorisée, exactement : **« la pression
atteint mécaniquement un état cinétiquement inaccessible à P=0 dans le temps MD disponible »** —
**jamais** « vieillissement accéléré ». Physiquement, la pression **ralentit** le taux intrinsèque
(ΔV > 0, dTg/dP ≈ +100 K/GPa) ; l'« accélération » du titre de thèse est un **chemin procédé**, pas
un taux.

**Méthode (pré-enregistrée, figée avant tout run — `runs/phase5/PREREGISTRATION.md`).**
- **Fork *branch-late / branch-once*** : après un équilibrage commun à T_hold/P=0, un seul point
  de bifurcation. **Référence** = null apparié (même wall-time, même T, même refroidissement, seule
  la pression diffère). **Traité** = comprime → maintient → décomprime → rééquilibre. Les deux
  branches sont ensuite refroidies *identiquement* à 150 K → le Δ mesuré est **purement** l'histoire
  en pression.
- **T_hold = 350 K** (le paramètre physique clé) : ~25–50 K sous le Tg *apparent* MD, au-dessus du
  Tg expérimental → « près-mais-sous Tg » au sens de l'échelle de temps de la simulation.
- **Ladder** {0.05 (contrôle élastique), 0.1, 0.5, **0.8 = presse grand-volume de la thèse**, 1.0,
  2.0} GPa. Le **0.8 GPa est le point prioritaire** (directement comparable au dispositif expérimental).
- **Observables**, toutes en **déformation réduite** relative au V₀ de la référence : **Δe_IS
  apparié** (PRIMAIRE), Δdensité retenue, Δvolume libre (sonde dure, PALS-analogue), Δg(r)/coordination,
  Δliaisons H. Estimateur : block-averaging intra-run + différence appariée same-seed inter-seeds.
- **Deux contrôles obligatoires** (pas des checks post-hoc) : **#1** dérive de sur-densification
  (rapporter le Δ *au-dessus* de la dérive propre de la branche référence) ; **#2** e_IS et densité
  couplés par le même potentiel (décomposer Δe_IS en part densité-expliquée + excès ; ne compter
  Δe_IS et Δρ comme deux confirmations indépendantes).
- Outillage : [src/mdtools/pressure.py](src/mdtools/pressure.py) (fork + observables + contrôles),
  [scripts/phase5_smoke.py](scripts/phase5_smoke.py), [scripts/phase5_probe.py](scripts/phase5_probe.py).

![Schéma du protocole : pression(t) traité (rampe/maintien/décompression) vs référence plate à P=0 ; température(t) commune aux deux branches](figures/phase5/phase5_fig2_protocole_fork.png)

*Figure P5-protocole — Le fork apparié *branch-late/branch-once*. En haut, la pression : la branche
**traitée** (rouge) comprime → maintient 50 ps → décomprime, la branche **référence** (bleu) reste à
P=0. En bas, la température : **identique aux deux branches** (chauffe à 350 K, puis refroidissement
et échantillonnage communs à 150 K). Seule l'histoire en pression diffère → toute différence finale
lui est imputable, et les biais communs (taille finie, sur-densification MACE) **s'annulent** dans le
Δ apparié. C'est le design qui rend la Phase 5 défendable là où le Tg absolu ne l'était pas.*

**Résultat — smoke-test (1 paire, holds courts, 2026-07-02).**
- **Plomberie OK de bout en bout** : fork OK, MTK tient la pression (7916/8000 bar sous charge),
  toutes les relaxations e_IS convergées, exit 0. Wall 79.8 min (~91 ms/pas au repos).
- **T_hold = 350 K → VERROUILLÉ (H20)** : régime **plastique** confirmé, densification retenue
  **+1.66 %** à 150 K/P=0, survit au refroidissement, pas d'écoulement.
- **⚠ Δe_IS = +0.55 meV/atome (POSITIF)** et excès (contrôle #2) ≈ 0 → lecture initiale « **plus
  dense mais PAS plus profond** » : densification *mécanique*, pas un bassin plus profond. Cohérent
  avec la physique ΔV > 0 (état dense cinétiquement piégé) — mais dans le bruit à 1 paire.

![Schéma du paysage d'énergie : le traité est poussé vers un bassin plus dense mais un peu plus haut (mécanique), pas vers un bassin plus profond](figures/phase5/phase5_fig3_dense_pas_profond.png)

*Figure P5-smoke — La lecture initiale du smoke-test, sur le paysage d'énergie. La pression pousse
le verre traité (rouge) vers un état **plus dense** mais dont l'e_IS est un peu **plus haute**
(+0.55 meV/atome, dans le bruit) — il est plaqué contre le mur répulsif : c'est **mécanique**. Une
*vraie* relaxation serait un bassin **plus profond à densité égale** (flèche verte), non observée à
2 ps. Ce schéma pose la question que la sonde à maintien long va trancher.*

**Résultat — sonde d'approfondissement (1 seed, 0.8 GPa, maintien long 200 ps, cueq, 2026-07-03).**
Un run unique donnant toute la courbe Δe_IS(t_hold) :

| t_hold (ps) | ρ (sous 0.8 GPa) | Δe_IS brut (meV/atome) | excès densité-corrigé (contrôle #2) |
|---|---|---|---|
| 0 | 1.534 | 0.00 | 0.00 |
| 50 | 1.564 | −1.86 | **−1.30** |
| 100 | 1.557 | −2.28 | **−1.85** |
| 150 | 1.548 | −2.31 | **−2.05** |
| 200 | 1.551 | −2.34 | **−2.02** |

![Deux panneaux : Δe_IS (brut et excès densité-corrigé) qui descendent à ~-2 meV/atome et saturent vers 100-150 ps ; densité qui monte à +2 % puis redescend à +1,1 %](figures/phase5/phase5_probe_deepening.png)

*Figure P5-sonde (H21) — L'argument qui **renverse** le smoke. À gauche, Δe_IS en fonction du temps
de maintien sous 0.8 GPa : la courbe brute (bleu) **et** l'excès densité-corrigé (rouge, le
contrôle #2) descendent tous deux à ~−2 meV/atome et **saturent vers 100–150 ps**. Le fait que
l'excès survive (~86 % du signal brut) prouve que ce n'est **pas** de la densification. Preuve
indépendante à droite : la densité monte à +2.0 % (50 ps) puis **redescend à +1.1 %** (200 ps)
**pendant que** e_IS continue de baisser → e_IS et ρ sont **découplés** → c'est du **vrai
vieillissement**. Le smoke se trompait par manque de temps ; la saturation fixe le maintien du cœur
à 150 ps.*

**Verdict (H21 — renversée).** **Le smoke se trompait par manque de temps.** À 2 ps : pas
d'approfondissement. À ~100–150 ps : le verre **s'approfondit de ~2 meV/atome** et l'**excès
densité-corrigé survit** (−2.0 meV/atome ≈ 86 % du signal brut → **vrai vieillissement, pas
densification**). Preuve indépendante du découplage : la densité *redescend* de +2.0 % (50 ps) à
+1.1 % (200 ps) **pendant que** e_IS continue de baisser. La courbe **sature vers 100–150 ps**.
→ **Durée de maintien du cœur révisée : 50 → 150 ps.** cueq mesuré ~34 ms/pas (2.7× plus rapide)
→ cœur 4 paires ≈ 1.5 jour-GPU.

**Ce qui reste.** Le **cœur** (0.8 GPa × 4 paires, seeds 1001–1004) n'a **pas encore tourné** : il
mesurera si ce bassin plus profond **survit à la décompression** (retenu à P=0) — la sonde n'a
mesuré l'approfondissement que *sous* pression (le prérequis).

**Fichiers.** `runs/phase5/PREREGISTRATION.md`, `runs/phase5/smoke_seed1001_p0.8GPa.json`,
`runs/phase5/probe_seed1001_p0.8GPa.json`.

---

## §4 — Doctrine de méthode (ce qu'on a appris sur *comment* travailler)

Au-delà des résultats, le projet a cristallisé une manière de faire. C'est peut-être le livrable
le plus transférable vers la thèse.

**1. Découpler le potentiel selon la phase.** MACE reste sur ce pour quoi il est validé (structure,
énergétique, densité statique) ; toute phase limitée par la *dynamique* passe à un champ de forces
classique (Phase 6). On ne force pas un outil hors de son domaine.

**2. La triade anti-overclaim, répétée dans chaque rapport.** (a) aucun paramètre dynamique absolu ;
(b) tout nombre est une différence appariée ou est étiqueté exploratoire ; (c) la sur-densification
de MACE est quantifiée et soustraite, pas ignorée.

**3. Le différentiel apparié same-seed.** Quand un biais commun (sur-densification) contamine une
observable, on ne mesure pas la valeur absolue mais une **différence** traité − référence à seed
identique, où le biais s'annule au premier ordre. C'est ce qui rend la Phase 5 défendable là où la
Phase 3.5 (valeur absolue) a échoué.

**4. Les portes de validation « known-answer » avant toute conclusion.** Chaque instrument doit
d'abord retrouver un nombre connu d'avance (Phase 4 : 20/20). Tant que ce n'est pas tout vert, aucun
outil ne sert à une conclusion. Le pré-enregistrement (Phase 5) fige protocole, observable,
estimateur et taille d'effet *avant* la moindre donnée, pour qu'un résultat ne soit pas
réinterprétable a posteriori.

**5. Distinguer *bruit* de *biais*.** Le Tg est bruité (±95 K, aléatoire, se réduit en 1/√N par
moyenne sur seeds) ; la densité est biaisée (sur-densification, systématique, ne s'annule que par
différentiel). Deux pathologies, deux remèdes — les confondre mène à de fausses conclusions.

**6. Honnêteté sur les échecs.** Un résultat négatif bien établi (l'extrapolation Tg qui échoue,
la dynamique inaccessible, « dense mais pas profond ») est un *résultat*, pas une faute — et il
oriente la suite. Les erreurs corrigées (le faux « < 0.1 % », le D3 à ne pas ajouter, le bug
`if traj:`) sont consignées, pas effacées.

---

## §5 — État courant & prochaines étapes

**Fait.** Phases 0 → 4.5 complètes. Verre de sorbitol construit, caractérisé, et validé amorphe.
Permis de pression tranché (B₀ bon, cadrage en déformation réduite). Phase 5 pré-enregistrée,
plomberie validée, T_hold verrouillé, approfondissement sous pression démontré et durée de maintien
calibrée.

**Prochaine action concrète.** Lancer le **cœur de la Phase 5** : 0.8 GPa × 4 paires (seeds
1001–1004), maintien 150 ps, cueq activé, ~1.5 jour-GPU de nuit. Livrable : mesurer si le bassin
plus profond **survit à la décompression** (Δe_IS et Δρ retenus à P=0), lire σ_δ, et n'ajouter des
seeds que si |δ|/σ_δ < 2. Puis le **ladder** {0.05, 0.1, 0.5, 1.0, 2.0} GPa pour la courbe
dose-réponse et le fit e_IS(ρ) du contrôle #2.

**Ensuite (plan `PLAN_phases4-7.md`).**
- **P5b** — corrélation de mobilité (le verre plus profond bouge-t-il moins ?), **MACE obligatoire**
  (même PES que P5).
- **P6** — volume d'activation ΔV dans le liquide surfondu, **en champ de forces classique**
  (OPLS-AA/GAFF) : propriété dynamique générique → pire cas pour MACE, meilleur cas pour le classique.
  Glycérol d'abord (benchmark propre), sorbitol exploratoire. Annexe : pont théorique **ECNLE** pour
  prédire τα sur ~14 décades depuis la structure statique.
- **P7** (optionnel) — transfert à une vraie API instable (indométacine ; test discriminant
  nifédipine/félodipine). Prérequis : refaire le permis EoS sur un cristal d'indométacine (la
  confiance EoS **ne se transfère pas** d'une chimie à l'autre).

**Idée pour GitHub.** Ce cahier + `CLAUDE.md` + `README.md` + `PLAN_phases4-7.md` forment déjà un
dossier de projet cohérent. Le dépôt n'est pas encore sous git (`git init` à faire) ; `.gitignore`
exclut déjà `runs/` (trajectoires lourdes) — penser à committer les JSON de résultats et les
`figures/` qui portent les conclusions.

---

## §6 — Représentations & livrables dérivés (pour communiquer le projet)

Au-delà du récit, plusieurs représentations exploitent ce que le projet a de spécial (la démarche
par hypothèses, la frontière de faisabilité, les différentiels appariés). Toutes se régénèrent sans
GPU (`bash reproduce/run_all.sh cpu-all`).

**Interactif & synthèse**
- **[Atlas des verdicts](docs/index.html)** — les 21 hypothèses en page interactive filtrable
  (source [docs/hypotheses.json](docs/hypotheses.json), générée + validée par
  [analysis/build_atlas.py](analysis/build_atlas.py) : chaque verdict pointe vers une figure/JSON
  existants). **11 confirmées · 8 réfutées · 2 nuancées.**
- **[Table de benchmark](docs/benchmark.md)** — MACE-OFF vs expérience vs verdict, valeurs lues en
  direct des JSON ([analysis/make_benchmark_table.py](analysis/make_benchmark_table.py)).
- **[RESULTS.md](RESULTS.md)** — « papier exécutable » : la section résultats régénérée depuis les
  JSON ([analysis/regenerate_results.py](analysis/regenerate_results.py), cf. [paper/](paper/README.md)).
- **[Note résultats négatifs & méthode](docs/negative_results_note.md)** — pourquoi l'extrapolation
  de Tg échoue et ce qui survit (brouillon de chapitre d'intro de thèse).

**Figures de synthèse** (nouvelles, régénérables via `analysis/fig_*.py`)

![Frontière de capacité : ce que la MD-MLIP mesure de façon fiable vs ce qui est hors de portée](figures/synthese/capability_frontier.png)

*La frontière de capacité — l'étoile polaire (§1) en une image conçue : observables fiables
(statique / énergétique / apparié) vs mur des ~15 décades. Chaque observable est étiqueté par
l'hypothèse qui l'a épinglé.*

![Tg vs vitesse de trempe avec la bande de bruit ±95 K qui engloutit la tendance](figures/synthese/tg_rate_seedscatter_fused.png)

*Le résultat négatif emblématique en un panneau : la tendance Tg(vitesse) existe (~50 K/décade) mais
le bruit inter-seeds ±95 K l'avale, et l'extrapolation n'épingle pas le 270 K expérimental (H8/H9).*

![e_IS et densité se découplent sous pression : dense d'abord, profond ensuite](figures/phase5/phase5_eis_dose_response.png)

*Le mécanisme de la Phase 5 : la densité saute (mécanique) puis redescend, pendant que e_IS
s'approfondit et sature vers ~100–150 ps — vrai vieillissement, pas densification (H21).*

![Pourquoi le différentiel apparié rend un potentiel biaisé exploitable](figures/synthese/paired_differential_explainer.png)

*La doctrine en une image : la valeur absolue est noyée par ±95 K (gauche) ; le fork same-seed
annule le biais commun et laisse un Δ propre (droite).*

**Rigueur & reproductibilité**
- **[Capsule de reproductibilité](reproduce/README.md)** — provenance ([manifeste SHA-256](reproduce/make_manifest.py)),
  ordre d'exécution ([run_all.sh](reproduce/run_all.sh)), et **suite pytest known-answer**
  ([tests/test_validation_gates.py](tests/test_validation_gates.py), 19 tests verts) qui prouve que
  le code d'analyse est correct avant toute conclusion.
- **[Gabarit de pré-enregistrement](PREREGISTRATION_TEMPLATE.md)** — pré-enregistrer une *simulation*
  (question / observable / estimateur / contrôles figés avant les données), généralisé depuis la Phase 5.

---

## Annexe A — Inventaire de la librairie `src/mdtools/`

Blocs réutilisables, typés, à intention physique documentée. La logique vit ici (petites fonctions
pures) ; les `scripts/` restent minces. Groupés par phase.

**Fondations (Phase 0–1)**
- **`environment.py`** — introspection de l'environnement de calcul (le GPU est-il vu ? snapshot
  versions/VRAM pour reproductibilité). `gpu_report()`, `print_gpu_report()`.
- **`potentials.py`** — mise en place du potentiel MACE-OFF. `make_mace_off_calc(model, device,
  default_dtype, enable_cueq)`.
- **`seeds.py`** — reproductibilité des entrées stochastiques (vitesses initiales, bruit
  thermostat). `set_global_seed(seed=1234)`.
- **`io_utils.py`** — sauver la configuration de run avec chaque sortie. `save_run_config()`.
- **`build.py`** — SMILES → coordonnées 3D via RDKit (embed + MMFF). `molecule_from_smiles()`.
- **`optimize.py`** — optimisation géométrique (descente sur la PES). `relax(atoms, fmax, ...)`.
- **`geometry.py`** — contrôles post-relaxation. `measure_bonds()`, `rmsd_com_removed()`.

**MD périodique (Phase 2–3)**
- **`crystal.py`** — cristaux périodiques : cell + PBC, tuilage image-minimale, densité.
  `load_cif()`, `make_supercell_min_length()`, `density_g_cm3()`, `crystal_report()`.
- **`amorphous.py`** — configurations désordonnées à densité liquide via Packmol.
  `box_length_for_density()`, `build_packmol_box()`.
- **`md.py`** — drivers MD (NVE/NVT/NPT) + logging thermodynamique. `initialize_velocities()`,
  `MDRecorder`, `run_nvt()`, `run_npt_berendsen()`, `run_quench()`, `run_npt_mtk()`.

**Estimation de Tg (Phase 3.5)**
- **`tg.py`** — localiser Tg et modéliser sa dépendance à la vitesse. `estimate_tg()` (intersection
  liquide/verre durcie), `fit_tg_linear_log()`, `fit_tg_vft()`, `analyze_tg_rate()`, `plot_tg_vs_rate()`.

**Boîte à outils différentielle (Phase 4)**
- **`trajutils.py`** — conventions de trajectoire *verrouillées* (COM, boîte, unwrapping) partagées
  par tous les modules. `read_frames()`, `molecular_com()`, `com_trajectory_unwrapped()`, `ase_to_freud_box()`.
- **`stats.py`** — barres d'erreur honnêtes (données corrélées) + machinerie appariée.
  `block_average()` (Flyvbjerg–Petersen), `integrated_autocorr_time()`, `paired_difference()`,
  `n_pairs_for_effect()`.
- **`structure.py`** — discriminateurs cristal/verre statiques. `rdf_com()`, `rdf_all()`,
  `structure_factor()` (avec masque de confiance q_min), `steinhardt()`, `classify_amorphous()`.
- **`dynamics.py`** — mobilité/relaxation. `msd()`, `diffusion_coefficient()` (refuse D sans régime
  diffusif), `self_overlap()`, `non_gaussian_alpha2()`, `fs_self()`, `kww_fit()`.
- **`landscape.py`** — structures inhérentes (Stillinger–Weber). `inherent_structure()` (cellule
  figée, float64, LBFGS), `sample_inherent_structures()`, `paired_delta_e_is()`.
- **`freevolume.py`** — volume libre / cavités (pont densité→mobilité, Cohen–Turnbull).
  `voronoi_cell_volumes()`, `grid_probe_cavities()` (analogue PALS).
- **`hbonds.py`** — réseau de liaisons H (cohésion des polyols). `find_donors_acceptors()`,
  `count_hbonds()`, `hbond_lifetime()` (Luzar–Chandler).

**Pression appariée (Phase 5)**
- **`eos.py`** — fits d'équation d'état pour le permis P4.5. `birch_murnaghan_*`, `vinet_energy`,
  `fit_ev()`, `pressure_from_stress_trace()`, `signed_residual_diagnostic()`.
- **`pressure.py`** — le fork apparié same-seed + observables en déformation réduite + contrôles de
  sur-densification. `pressure_treatment()`, `reference_branch()`, `cool_and_snapshot()`,
  `reduced_density`/`volumetric_strain`/`retained_densification`, `overdensification_drift_control()`
  (contrôle #1), `eis_vs_density_fit`/`eis_excess_delta` (contrôle #2), `static_observables()`.

---

## Annexe B — Glossaire des concepts MD rencontrés

Volet apprentissage — chaque terme est apparu à une phase précise. Le concept le plus réutilisé du
projet, en image :

![Mode d'emploi de g(r) : on se place sur un atome, on compte les voisins dans un anneau, on divise par la densité moyenne ; pics = couches de voisins, retour à 1 = plus d'ordre](figures/concepts/rdf_concept_schematic.png)

*Figure glossaire — La fonction de distribution radiale g(r), mode d'emploi. On se place sur un
atome (rouge), on compte les voisins dans un anneau [r, r+dr] et on divise par ce qu'on aurait dans
un gaz parfait. Les pics = couches de voisins successives ; le retour à 1 (et plat) = plus aucune
corrélation = désordre. C'est la brique de lecture des figures P3-box et P4.*

- **Potentiel interatomique / MLIP** — fonction qui rend énergie + forces d'une configuration
  d'atomes. MACE-OFF est un *foundation model* appris sur DFT, précis pour les organiques. *(P0)*
- **PES (surface d'énergie potentielle)** — l'énergie en fonction des positions ; la MD s'y déplace,
  l'optimisation y descend. *(P1)*
- **Optimisation géométrique** — descente vers le minimum de PES le plus proche, sans temps ni
  température. *(P1)*
- **Ensembles** — **NVE** (isolé), **NVT** (T fixée par thermostat), **NPT** (P fixée par barostat,
  la boîte respire). *(P2)*
- **Thermostat** (Langevin) — maintient la température en échangeant de l'énergie. **Barostat**
  (Berendsen rapide/approché ; **MTK** rigoureux) — maintient la pression en ajustant le volume. *(P2, P2.5)*
- **Melt-quench** — fondre puis refroidir vite pour vitrifier ; voie canonique de formation du verre. *(P3)*
- **Tg (transition vitreuse)** — température où le liquide surfondu se fige en verre ; localisée par
  le kink des courbes énergie-T ou densité-T. Très sensible à la vitesse de trempe. *(P3, P3.5)*
- **VFT (Vogel–Fulcher–Tammann)** — loi de ralentissement utilisée pour extrapoler Tg(vitesse). *(P3.5)*
- **ΔCp** — saut de capacité calorifique liquide→verre à Tg ; grandeur *thermodynamique* bien
  capturée par MD. *(P3-study)*
- **g(r) (RDF)** — fonction de distribution radiale ; retour à 1 = pas d'ordre longue distance =
  amorphe. *(P3-box, P4)*
- **S(q) (facteur de structure)** — transformée de Fourier de g(r) ; ce que voit un diffractomètre.
  Angle mort sous q_min = 2π/L (taille finie). *(P4)*
- **q6 / q4 de Steinhardt** — paramètres d'ordre bond-orientationnel ; discriminent cristal (élevé,
  resserré) et verre (bas, large). *(P4)*
- **MSD / D** — déplacement quadratique moyen ; sa pente donne le coefficient de diffusion D — non
  mesurable si le régime diffusif (pente 1) n'est pas atteint. *(P4)*
- **Fs(q,t) / Q(t) / τα / KWW** — corrélateurs de relaxation structurale ; τα = temps de relaxation α,
  ajusté par une exponentielle étirée (KWW, exposant β). *(P4)*
- **e_IS (énergie de structure inhérente)** — énergie du minimum de PES sous une configuration
  (Stillinger–Weber) ; « profondeur » dans le paysage, sans agitation thermique. *(P4, P5)*
- **Volume libre / cavités** — espace vide accessible ; pont densité→mobilité (Cohen–Turnbull),
  analogue PALS. *(P4, P5)*
- **B₀ (module de compressibilité) / EoS (Birch–Murnaghan, Vinet)** — raideur en compression ;
  *courbure* de la courbe E–V. MACE la reproduit même quand il rate le *minimum*. *(P4.5)*
- **Déformation réduite** — mesurer volumes/densités relativement au V₀ du potentiel lui-même, pour
  annuler le biais V₀ absolu. *(P4.5, P5)*
- **ΔV (volume d'activation)** — ΔV = RT·(∂ln τα/∂P) ; > 0 signifie que la pression *ralentit* la
  relaxation. *(thèse, P6)*
- **Différentiel apparié same-seed** — mesurer traité − référence à graine identique pour annuler un
  biais commun. *(P5)*

---

## Annexe C — Environnement & reproductibilité

**Matériel.** RTX 4080 SUPER (16 Go VRAM, driver Windows 591.86, compute 8.9), Ryzen 9800X3D
(8 cœurs), 32 Go RAM. La **VRAM est la contrainte dure** : quelques milliers d'atomes max avec MACE.

**OS / pile.** Windows 11 hôte + **WSL2 Ubuntu 24.04** (tout tourne dans WSL2 ; le GPU passe via le
driver Windows — *ne jamais* installer de driver NVIDIA Linux dans WSL2). Env conda `md`
(Python 3.11) : `torch 2.12.1+cu130`, `mace-torch 0.3.16`, `ase 3.29.0`, `e3nn 0.4.4`. Modèle
MACE-OFF **medium** en cache. Installation reproductible via
[scripts/setup_wsl.sh](scripts/setup_wsl.sh) (idempotent). Détail dans [README.md](README.md).

**cuEquivariance** (adopté en Phase 5) : `cuequivariance 0.10.0` + `cuequivariance-ops-torch-cu13`.
Vérifié single-point sur 416 atomes : **float64 exact** (≡ non-cueq à 1e-6 meV/atome, c'est le chemin
e_IS), float32 à 0.15 meV/atome (arrondi bénin). Règle : cueq activé partout, jamais mélanger
cueq/non-cueq dans une même comparaison.

**Conventions (rappel `CLAUDE.md`).** Unités ASE (eV / Å / amu). Graine fixée (**1234** pour la
plupart des runs ; 1001–1008 pour le seed-scatter et Phase 5). Sauver la config complète (T, P, pas,
steps, modèle, seed) avec chaque sortie. Trajectoires en `.traj`/`.xyz`, thermodynamique en `.csv`.

**Débit mesuré** (416 atomes, MACE-OFF medium, RTX 4080 SUPER) : ~**142 ms/pas** float32 sans cueq
(nuit, faible contention) → jusqu'à ~840 ms/pas en journée sous forte contention ; **~34 ms/pas**
avec cueq. *Conséquence dure : les phases lourdes tournent de nuit / GPU dédié, cueq activé.*

**Cartographie des sorties.** `runs/phaseN/` = résultats (JSON) + trajectoires (gitignorées) ;
`figures/` = tous les tracés portant les conclusions ; `analysis/` = scripts de figures (ne
dépendent que des JSON, relançables sans GPU) ; `structures/` = CIF d'entrée (paracétamol form I
COD 2007205, γ-sorbitol COD 2300046).

---

*Fin du cahier. Dernière mise à jour : 2026-07-03. Ce document est vivant : ajouter une entrée
datée par phase franchie, et un post-scriptum daté pour toute correction (ne jamais réécrire
l'historique en silence — c'est la valeur du carnet).*
