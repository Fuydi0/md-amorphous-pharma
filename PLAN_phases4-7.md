# Plan révisé — Phases 4 à 7 : traitement par pression des verres pharmaceutiques amorphes

> Version révisée après (1) la recherche littérature du 2026-07-02 sur la faisabilité des
> paramètres dynamiques par MD, et (2) la revue critique du plan initial. À lire avant exécution.
> Roadmap de référence : voir `CLAUDE.md`. Mémoire liée :
> `memory/dynamic-params-need-classical-or-hpc.md`, `memory/mace-off-paracetamol-accuracy.md`.

---

## 0. Étoile polaire — ce que ce matériel + MACE peut et ne peut pas faire

Toute la structure des phases découle d'un seul fait établi par la recherche :

> **La MD directe ne couvre que ~5 des ~15 décades de ralentissement qui séparent le liquide
> du verre.** Le Tg expérimental (τα ≈ 100 s) et la dynamique lente du verre sont hors de portée
> de *toute* MD brute, quel que soit le potentiel ou la machine. En plus, MACE-OFF n'est validé
> (Kovács et al., JACS 2024) que pour des propriétés **d'équilibre et de structure** — densités,
> RDF, géométries, énergétique — **jamais** pour Tg, τα, viscosité ou diffusion. Débit typique :
> ~2,5 ns/jour à 1000 atomes même sur A100.

**Conséquence directive.** On ne cherche PAS de paramètres dynamiques *absolus* par simulation
brute (c'est ce qui a produit les ±100 K de bruit en Phase 3.5). On exploite les deux régimes forts :

| Régime | Force / faiblesse | Ce qu'on y met |
|---|---|---|
| **Statique / énergétique** (point fort validé de MACE) | énergies, minimisations, densité, structure | e_IS, EoS, RDF, S(q), Steinhardt |
| **Endpoint / différentiel apparié** (régime fort de la MD) | une *différence* annule les biais communs | Δe_IS, Δρ retenue, Δvolume libre (P5) |
| **Dynamique lente absolue** (régime faible — à éviter) | τα, Tg, fragilité, D absolus | *hors périmètre ; on ne les revendique pas* |

**Découplage des potentiels par phase** (application de la reco de la recherche). MACE reste sur
ce pour quoi il est validé ; les phases limitées par la *dynamique* passent à un champ de forces
classique, 100–1000× plus rapide et statistiquement exploitable sur ce GPU :

| Phase | Potentiel | Raison |
|---|---|---|
| P4  (boîte à outils, e_IS) | **MACE float64** (e_IS) / CPU pur (le reste) | énergétique statique = point fort |
| P4.5 (EoS / module B₀) | **MACE-OFF** + cross-check **MACE-MP-0** (option D3) | dérivée en pression à valider |
| P5  (endpoints appariés) | **MACE (`run_npt_mtk`)** | différentiels statiques/énergétiques |
| P5b (mobilité du verre traité) | **MACE** (même PES que P5, obligatoire) | compare des structures issues de P5 |
| P6  (ΔV, liquide surfondu) | **champ de forces classique** (OPLS-AA/GAFF) | propriété générique du sorbitol, dynamique → classique |
| P7  (transfert API) | MACE + classique selon la sous-phase | idem par analogie |

> Route optionnelle B de la recherche — **théorie ECNLE** (Mirigian–Schweizer) : prendre le Tg /
> la structure de P4–P5 en entrée et prédire τα/D sur ~14 décades jusqu'à 100 s, *sans* simuler
> la dynamique lente. Voir P6, en annexe. C'est la seule voie vers des chiffres dynamiques
> quantitatifs sur cette station, mais elle n'est pas sur le chemin critique.

**Ce que ce plan NE revendique PAS** (à répéter dans chaque rapport) : aucun Tg dynamique absolu,
aucun τα ou D à la définition expérimentale, aucune fragilité extrapolée à la vitesse expérimentale.
Tous les nombres dynamiques sont soit des **différences appariées** dans la fenêtre accessible en ns,
soit explicitement étiquetés *exploratoires*.

---

## P4 — Boîte à outils différentielle, CPU-only, auto-calibrée sur les trajectoires existantes

**Objectif.** Écrire la librairie d'analyse manquante en fonctions pures (dans `src/mdtools/`) qui
lisent les `runs/*.traj` déjà écrits, et **prouver que chaque instrument reproduit un nombre connu**
sur le verre de sorbitol de référence avant de l'utiliser pour une conclusion sous pression.

**Lien thèse.** Phase habilitante : ni l'énergie de structure inhérente (lecture procédé) ni τα/ΔV
(lecture cinétique) n'existent aujourd'hui dans le repo.

### Observables clés
- **e_IS** (énergie de structure inhérente, meV/atome) — observable-titre du procédé. Snapshots
  décorrélés (espacement ≥ quelques ps), **copie indépendante** des `atoms`, calculateur MACE
  **float64**, minimisation **FIRE positions seules, cellule figée**, `fmax ≤ 1e-3 eV/Å`. Retourne
  moyenne e_IS ± SEM. **Ne jamais relaxer la cellule pendant la minimisation** (double-comptage du
  signal de volume).
- **g(r) + coordination** (freud) — test de régression contre le « plat à 1 dès ~3 Å » de Phase 3.
- **S(q)** (freud), rapporté seulement pour `q ≥ q_min = 2π/L ≈ 0.42 Å⁻¹` (L ≈ 14.9 Å à 416 atomes,
  ρ≈1.45). **Correction de nomenclature :** l'angle mort sous 0.42 Å⁻¹ est de la structure
  grande-échelle / compressibilité `S(q→0)` et de l'hétérogénéité nanométrique — **PAS** le FSDP.
  Le vrai FSDP du sorbitol est plus haut (~0.8–1.5 Å⁻¹) et **accessible**. Étiqueter l'angle mort
  correctement.
- **Steinhardt q6/q4** sur les centres de masse moléculaires → discrimination amorphe/cristallin.
- **MSD-COM** sur coordonnées déwrappées, avec **porte log-log pente==1** qui refuse d'ajuster D
  sans régime diffusif ; **self-overlap Q(t)** (proxy τα robuste en petite boîte) ; **α₂(t)** non-gaussien.
- **F_s(q*,t)** au premier pic de S(q) + fit **KWW** (A, τ, β).
- **Volume libre** deux façons — **mener avec la grille/sonde dure** (analogue PALS, mieux
  conditionnée à 16 molécules) ; Voronoï par COM en second, avec avertissement de sous-échantillonnage
  (16 points COM/frame → gros SEM, ne pas en faire un arbitre).
- **Liaisons H** (MDAnalysis, listes donneurs/accepteurs explicites du sorbitol).
- **SEM par block-averaging (Flyvbjerg–Petersen)** + temps d'autocorrélation, routé dans **tous** les
  rapports moyennés dans le temps.

### Portes de validation (avant tout usage) — CALIBRÉES
- **e_IS, robustesse minimiseur :** exiger l'insensibilité au minimiseur de la **distribution** de
  e_IS sur les snapshots (FIRE vs L-BFGS), tolérance **quelques meV/atome** — **pas** `<1 meV/atome`
  par snapshot. *Raison : les bassins d'un système moléculaire mou sont denses ; deux minimiseurs
  peuvent légitimement tomber dans des minima voisins et diverger de quelques meV/atome sans bug.*
  Démontrer aussi float32 ≠ float64 (justifie float64 pour e_IS).
- **MSD :** pente 1 sur particule libre synthétique ; D≈0 sur le cristal de paracétamol (contrôle négatif).
- **Steinhardt :** q6 large sur le verre vs pic net sur le cristal (contrôle positif).
- **Ancre ΔCp :** ré-extraction via `stats.py` retombe sur **0.89 ± 0.08 J/g/K**. **Étiqueter
  honnêtement** : si 0.89 est notre propre nombre MD antérieur, c'est une **régression de
  reproductibilité du pipeline**, pas une validation vérité-terrain. (Comparer aussi à l'expérimental
  sorbitol si disponible.)

### Faisabilité
Zéro contention GPU pour structure/dynamique/volume libre/H-bonds/stats — post-traitement CPU pur des
`.traj` de 416 atomes. Seul e_IS demande MACE ; peu de snapshots bien espacés, échantillonnage complet
réservé à une courte fenêtre GPU plus tard.

---

## P4.5 — Porte de validation EoS / module de compressibilité (« le permis de pression »)

**Objectif.** Avant de comprimer quoi que ce soit, valider la **dérivée en pression** de MACE-OFF
(module B₀, dV/dP) contre une vérité-terrain — le cristal de paracétamol form I déjà dans le repo —
et déclarer un **plafond de pression honnête** au-dessus duquel les résultats sont *exploratoires*.

**Lien thèse.** Toute la thèse pression repose sur une réponse en compression au moins qualitativement
correcte. Une géométrie ambiante à <0.1 % est *in-domain* et **ne garantit pas** la dérivée en
pression, *out-of-domain* pour un potentiel courte-portée sans dispersion explicite.

### Méthode
Courbe **P–V / E–V à 0 K** du paracétamol (compression froide, relaxation cellule à volume fixe ;
maille monoclinique → **relaxation anisotrope requise**), fit **Birch–Murnaghan / Vinet** sur ~−5 %
à +15 % de déformation (~0 à 2 GPa). Cross-check **MACE-MP-0 vs MACE-OFF**. Option **D3** (dispersion).
**Moniteur d'extrapolation** E / force-max / stress pour attraper le mode de blow-up catastrophique.

### Validation
- **Épingler la valeur B₀ de référence exacte AVANT le fit.** Ne pas gater contre une fourchette vague :
  le paracétamol form I est **plus mou** que « ~10–20 GPa » — viser la valeur expérimentale/DFT
  spécifique (plutôt **~8–12 GPa** ; sourcer la référence précise). Une cible fausse annule le gate.
- B₀ ajusté à **±10–20 %** de cette référence.
- **Valider toute la courbe P–V, pas un point.** *Raison : deux erreurs systématiques de signe opposé
  coexistent — sur-attraction par dispersion manquante vs ramollissement du PES foundation-model — et
  peuvent se compenser à une pression et se composer à une autre.*
- La pression jusqu'à laquelle B₀ matche devient le **plafond quantitatif**.

### ⚠ Branche d'échec (décidée maintenant, avant d'engager des jours-GPU en P5)
Si B₀ dévie de >20 %, si la courbe P–V est qualitativement fausse, ou si le moniteur détecte un blow-up :
1. **(a)** activer **D3** et re-gater ;
2. **(b)** plafond **dur** au dernier point valide, tout au-dessus = exploratoire ;
3. **(c)** basculer sur **MACE-MP-0** ou un **champ de forces classique** pour la partie pression.
Ne pas lancer P5 tant que la branche n'est pas tranchée.

### Faisabilité
Trivial sur le 4080 (~320 atomes, ~8–10 relaxations statiques, < 1 jour-GPU, pas de MD longue).

---

## P5 — PIÈCE MAÎTRESSE : traitement par pression apparié

**Objectif.** Tester la lecture procédé en Δ apparié same-seed : comprimer → maintenir près/au-dessus de
Tg → décomprimer à P=0 → rééquilibrer amène-t-il le verre de sorbitol dans un état **plus dense, à
e_IS plus basse, à volume libre plus faible, qui persiste après décompression** — plus profond qu'une
branche référence à P=0 en temps MD égal ?

**Lien thèse.** Lecture prioritaire de « accelerating structural relaxation via pressure-treatment ».

> **⚠ Reformulation de la revendication (anti-overclaim).** À P=0 près de Tg, le temps MD égal ne
> produit **quasiment aucun vieillissement** (mur des 15 décades). On ne compare donc pas
> vieillissement-pression vs vieillissement-thermique à armes égales. On montre que la pression
> **atteint mécaniquement un état cinétiquement inaccessible à P=0** dans le temps MD disponible.
> Formuler exactement ainsi dans le rapport — **pas** « vieillissement accéléré ».

### 🔴 Contrôle n°1 (priorité absolue) — l'artefact de sur-densification de MACE est SOUS l'observable-titre
MACE sur-densifie (~1 % paracétamol au chauffage, confirmé réel Phase 2.5, cf. mémoire). Les trois
signaux primaires (densité retenue, e_IS, volume libre) sont **précisément** les plus couplés à cet
artefact. Le Δ apparié ne l'annule que si l'erreur est *identique* dans les deux branches — or elle
dépend de densité/pression/histoire, et la branche traitée passe du temps à haute P *et* chaude près de
Tg. **À faire, comme contrôle de premier ordre (pas un check magnitude post-hoc) :**
- Mesurer explicitement la **dérive de sur-densification à P=0** depuis la branche **référence
  elle-même**, et la comparer à la dilatation thermique **expérimentale** du sorbitol si disponible.
- **Rapporter le Δ de P5 au-dessus de cette dérive**, jamais comme un nombre brut.
- La branche contrôle élastique est **nécessaire mais insuffisante** : elle teste plasticité vs
  élasticité, pas la dérive thermique de fond.

### 🔴 Contrôle n°2 — e_IS et densité couplés par le même potentiel
e_IS est l'énergie de l'IS *sous la même PES MACE* dont on valide la réponse en compression en P4.5.
Si MACE est trop attractif à haute densité, une IS plus dense reçoit une e_IS spurieusement basse →
« e_IS plus basse » ré-encode partiellement « plus dense ». **À faire :** tracer **e_IS vs densité**
le long du ladder et **tester si Δe_IS survit à densité appariée**. Ne **pas** compter Δe_IS et Δρ
comme deux confirmations indépendantes.

### Observables
- **PRIMAIRE : Δe_IS apparié** (traité − référence), meV/atome.
- **Δ densité retenue** après décompression à P=0 (densification permanente, pas élastique).
- **EXPLORATOIRE — courbe de récupération E(t)/ρ(t)** : enregistrer la *trajectoire* de l'énergie et de la
  densité pendant le maintien (traité vs référence appariée), **pas seulement l'état final**. Matérialise la
  lecture « thèse en miniature » (récupération d'enthalpie/volume) et donne le *film* du procédé. **Étiquette
  exploratoire/illustrative obligatoire** : à P=0 près de Tg la branche référence ne vieillit quasiment pas
  (mur des ~15 décades) et la variation de ρ sous pression est en partie **mécanique** (compression de la
  boîte), pas de la relaxation. Donc la **revendication quantitative reste sur l'endpoint** (Δe_IS, Δρ
  retenue) — **jamais** sur une pente / un « taux » de ces courbes (cf. reformulation anti-overclaim ci-dessus).
- **Δ volume libre** (mener grille/sonde dure), **Δg(r)/coordination**, **Δ liaisons H**.
- **Branche contrôle élastique** (~0.05–0.1 GPa) qui doit **récupérer totalement** au relâchement.
- **Contraste compression froide vs chaude** (près de Tg).
- **Steinhardt q6 + S(q)** pour distinguer « amorphe relaxé » de « partiellement cristallisé »
  — **null-check seulement** : à 16 molécules la boîte ne peut pas héberger un noyau critique, donc
  ce test ne *prouve* pas l'absence de cristallisation (voir note taille finie).

### Méthode
Branch-late/branch-once strict ; ladder de pression **{0.1, 0.5, 0.8, 1.0, 2.0 GPa} plafonné au ceiling
P4.5** — le point **0.8 GPa = 800 MPa reproduit exactement la presse grand-volume de la thèse ; c'est le
point PRIORITAIRE** à garantir si le budget GPU serre (les autres l'encadrent, et 0.8 est la condition
directement comparable au dispositif expérimental) ; compression **chaude** (près de Tg) ; `run_npt_mtk`.
**Pré-enregistrer** (rate, protocole de fork, réglages minimiseur, observable, estimateur, taille d'effet
cible, n requis) **avant** de lancer.

### Note taille finie (16 molécules)
Garder 416 atomes pour les différentiels **intensifs** (e_IS/atome, densité) où le Δ apparié annule le
biais de taille — c'est le point optimal wall-clock, et le seed-averaging bat l'agrandissement de boîte
pour ces observables. **Mais** les checks **structure/cristallisation et volume libre** sont faibles à
16 molécules. Option : un **bump modeste (32–64 molécules, ~800–1700 atomes, tient en VRAM)** dédié à
ces seuls checks, en gardant 416 pour e_IS/densité.

### Faisabilité & puissance
Formule appariée : **n ≈ 7.85·(σ_δ/δ)²** (= (z₀.₉₇₅+z₀.₈)²). Estimations : ~8 paires pour un effet
densité de 1.5 %, ~5 pour 2 %, ~2–3 pour 3 % ; e_IS plus silencieux (σ apparié ~2–5 meV/atome) → 1–3
paires pour une chute de 10–20 meV/atome. **Démarrer à 4 paires, mesurer σ_δ (l'inconnue), inspecter
|δ|/σ_δ, n'ajouter des seeds que si <2.** À 16 molécules, σ_δ peut sortir **plus haut** qu'assumé →
budgéter plus de paires. ~4–8 jours-GPU.

### Garde-fou magnitude
Repère « verre ultrastable d'indométacine » : un verre vraiment relaxé est **~0.8–1.4 % plus dense**
et **quelques J/g plus bas** en enthalpie (Ediger). Un Δ de cet ordre est crédible ; un effet ~10× plus
grand **trahit probablement l'artefact de sur-densification** et doit être **signalé, pas moyenné**.

---

## P5b — Corrélation de mobilité : le verre plus profond bouge-t-il moins ?

**Objectif.** Compléter le mécanisme de stabilité : montrer que le verre traité de P5 (e_IS plus basse,
volume libre plus faible) est **aussi moins mobile** que sa référence appariée, via des Δ de mobilité
**court-temps appariés** dans le liquide surfondu juste au-dessus de Tg — la seule fenêtre accessible.
On mesure un **Δ apparié**, pas un τα absolu dans le verre.

**Potentiel : MACE, obligatoirement** (même PES que P5 — on compare des structures issues de P5 ;
changer de potentiel casserait la comparaison).

**Lien thèse.** Ferme la 2ᵉ moitié de la phrase de thèse (relaxation ↔ mobilité réduite → résiste mieux
à la recristallisation). Pont mécaniste entre le résultat énergétique de P5 et l'endpoint stabilité.

**Validation-signe.** Le verre traité doit être **moins mobile** (Q(t) plus lent, D plus petit). S'il
est **plus** mobile → drapeau rouge (bug, ou sur-densification qui fuit dans la dynamique).

---

## P6 — Lecture cinétique subordonnée : volume d'activation ΔV (EN CLASSIQUE)

**Objectif.** Mesurer **signe et ordre de grandeur** de `ΔV = RT·(∂ln τα/∂P)_T` dans le liquide
surfondu, exclusivement dans la fenêtre accessible en ns, et démontrer **ΔV > 0** (la pression ralentit
la relaxation) — la raison physique pour laquelle la lecture procédé mène.

> **🔀 Changement majeur — potentiel CLASSIQUE, pas MACE.** ΔV est une propriété **générique** du
> sorbitol (pas d'un verre traité précis) et purement **dynamique** : c'est le pire cas pour MACE et
> le meilleur cas pour un champ de forces classique (OPLS-AA/GAFF, GROMACS/OpenMM), 100–1000× plus
> rapide, qui converge τα(P,T) avec de la vraie statistique. C'est aussi la phase la plus exposée à
> l'échec de sous-équilibration de la Phase 3.5 — le classique est ce qui la rend faisable.

**Lien thèse.** Résout la tension sémantique du titre : si la pression ralentit le taux intrinsèque
(ΔV>0), « accélérer la relaxation par la pression » ne peut désigner que le **chemin procédé** (P5/P5b).

### Méthode
- **Glycérol d'abord** comme polyol benchmark propre (données haute-P riches, pas d'anomalie).
  Confirmer **ΔV>0** et **dTg/dP** — *vérifier la valeur cible contre la référence spécifique choisie
  avant de gater* (ne pas coder en dur un nombre non sourcé).
- **Puis sorbitol, EXPLORATOIRE** (anomalie : fusion α/β, rupture de superposition sous P → un fit KWW
  mono-τ peut être insuffisant à haute P ; envisager KWW à distribution ou τ effectif).
- τα via **F_s(q*,t)** à T fixe pour P ∈ {0, 0.1, 0.2, 0.5, 1.0 GPa}. **Vérifier que F_s décroît
  réellement sous 1/e dans le run avant tout fit** (garde-fou anti Phase 3.5).

### Annexe optionnelle — pont théorique ECNLE (route B de la recherche)
Si des chiffres dynamiques *quantitatifs* (τα, D jusqu'à 100 s) deviennent nécessaires sans HPC :
alimenter la théorie **ECNLE** (Mirigian–Schweizer) avec le Tg/la structure de P4–P5. Hors chemin
critique ; c'est la seule voie vers la définition expérimentale de τα sur cette station.

### Faisabilité
Phase la plus coûteuse en échantillonnage (chaque point : équilibration ≫ τα + run assez long pour une
décroissance KWW propre). Le passage au **classique** la fait tenir sur le 4080. Faisable **seulement**
dans le liquide surfondu ; le τα du verre (100 s à Tg = 10¹¹ ns) est 11+ décades hors de portée.

---

## P7 — Capstone OPTIONNEL : transfert vers une vraie API instable

**Objectif.** Appliquer la méthode appariée rodée à l'**indométacine** (vraie API amorphe modérément
instable) et tester si les descripteurs MD peuvent **classer la stabilité physique**. Test discriminant :
paire appariée **nifédipine / félodipine** (Tg similaire, ~30× de différence de cinétique de cristallisation).

**Lien thèse.** Payoff pharma et pont composé d'entraînement → science de thèse. Le sorbitol est un
excellent glass-former pour développer la méthode mais un mauvais analogue pour stabiliser une API
instable (son instabilité réelle est pilotée par l'humidité).

**Prérequis.** Refaire la **porte EoS P4.5 sur un cristal d'indométacine** — la confiance EoS **ne se
transfère pas** d'une chimie à l'autre.

**Critère de succès.** Les descripteurs doivent placer la **félodipine plus stable que la nifédipine**
malgré des Tg proches. S'ils ne classent pas des cas connus, ils ne prédiront pas de nouveaux cas.
**Pré-engagement à rapporter honnêtement un classement négatif.**

---

## Récapitulatif — ordre d'exécution et portes dures

1. **P4** (CPU, zéro risque GPU) — débloque tout ; ne rien conclure tant que les portes de validation
   ne passent pas (e_IS distribution-stable, MSD pente-1/D≈0, q6 large/pic, ΔCp reproductible).
2. **P4.5** (< 1 jour-GPU) — **PORTE DURE** : brancher la contingence d'échec avant P5. Pas de plafond
   de pression valide ⇒ pas de P5 quantitatif.
3. **P5** (~4–8 jours-GPU) — pré-enregistrer ; contrôles n°1 (dérive sur-densification) et n°2
   (e_IS↔densité) obligatoires ; démarrer à 4 paires, adapter sur |δ|/σ_δ.
4. **P5b** (MACE) — validation-signe de mobilité.
5. **P6** (**classique** ; glycérol d'abord, sorbitol exploratoire).
6. **P7** (optionnel ; refaire P4.5 sur indométacine d'abord).

**Trois phrases à répéter dans chaque rapport :** (a) aucun paramètre dynamique *absolu* n'est
revendiqué ; (b) tout nombre est une différence appariée ou est étiqueté exploratoire ; (c) l'artefact
de sur-densification de MACE est quantifié et soustrait, pas ignoré.
