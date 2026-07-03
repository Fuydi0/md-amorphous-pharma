# Gabarit de pré-enregistrement d'une expérience *in silico*

> **Quoi.** Un canevas à remplir **avant** d'acquérir la moindre donnée, pour qu'un résultat ne
> puisse pas être réinterprété a posteriori. Pré-enregistrer une *simulation* (et pas seulement une
> expérience de labo) est une discipline distinctive de ce projet : elle fige la question,
> l'observable, l'estimateur, la taille d'effet cible et les contrôles avant de voir les chiffres.
>
> **Comment.** Copier ce fichier dans `runs/<phase>/PREREGISTRATION.md`, remplir chaque `⟨…⟩`,
> supprimer les rubriques non pertinentes. Une fois figé, toute déviation ultérieure s'ajoute en
> **post-scriptum daté** (rubrique 12), jamais glissée dans le texte.
>
> Exemple rempli de référence : [`runs/phase5/PREREGISTRATION.md`](runs/phase5/PREREGISTRATION.md).

---

## 0. Question, en une phrase
⟨La question testable, formulée pour qu'une seule réponse chiffrée puisse la trancher.⟩

**Ce qui n'est PAS revendiqué** (à répéter dans le rapport) : ⟨lister explicitement les grandeurs
hors périmètre — p. ex. aucun paramètre dynamique *absolu*, aucun « taux », etc.⟩. Formulation
autorisée exacte : « ⟨la phrase précise et défendable⟩ ».

## 1. Potentiel & système (figés)
| Élément | Valeur | Raison |
|---|---|---|
| Potentiel / cutoff / dtype | ⟨…⟩ | ⟨pourquoi ce choix ; cohérence avec les autres phases⟩ |
| Accélération (cueq…) | ⟨…⟩ | ⟨n'affecte pas la physique ? à vérifier⟩ |
| Système (taille, composition) | ⟨N molécules / atomes⟩ | ⟨point optimal wall-clock ; le Δ apparié annule quel biais ?⟩ |
| Configurations de départ | ⟨fichiers / seeds⟩ | ⟨indépendance des réplicats⟩ |

> **Réserve(s) consignée(s).** ⟨Toute hypothèse non testée mais acceptée, ex. transférabilité d'un
> paramètre depuis une autre chimie, et pourquoi c'est acceptable ici.⟩

## 2. Protocole (figé)
⟨Décrire le protocole pas à pas — schéma ASCII bienvenu. Si design apparié : le point de
bifurcation, ce qui est *commun* aux deux branches, ce qui diffère, et pourquoi la différence
finale est imputable au seul facteur étudié.⟩

## 3. Paramètre(s) physique(s) clé(s) et leur justification
⟨Le(s) réglage(s) qui portent le résultat (T, P, durée de maintien…), la valeur retenue, et le
raisonnement — sur **l'échelle de temps de la simulation**, pas l'échelle expérimentale. Garde-fous
« trop bas / trop haut ».⟩

## 4. Plan de variation / ladder (figé)
| Point | Valeur | Rôle |
|---|---|---|
| ⟨contrôle⟩ | ⟨…⟩ | ⟨ce qu'il doit faire — p. ex. récupérer totalement⟩ |
| ⟨point prioritaire⟩ | ⟨…⟩ | ⟨condition directement comparable à l'expérience⟩ |
| ⟨plafond⟩ | ⟨…⟩ | ⟨limite héritée d'une porte de validation ; au-delà = exploratoire⟩ |

## 5. Durées & rampes (fenêtre accessible, figées)
⟨Chaque segment, sa durée, son détail ; timestep. Caveat de taux si applicable (rampe/trempe des
ordres de grandeur plus rapide que l'expérience → rapporter un différentiel, pas un absolu).⟩

## 6. Observables (figées)
| Observable | Fonction / méthode | Rôle |
|---|---|---|
| **⟨PRIMAIRE⟩** | ⟨`module.fonction`⟩ | ⟨l'observable-titre⟩ |
| ⟨secondaires⟩ | ⟨…⟩ | ⟨…⟩ |
| *(exploratoire)* ⟨…⟩ | ⟨…⟩ | **étiquette exploratoire obligatoire** |

Toutes les grandeurs sensibles à un biais commun sont exprimées en **déformation/différence
réduite** relative à une référence appariée, jamais en absolu.

## 7. Estimateur & puissance (figés)
- **Intra-run** : ⟨SEM par block-averaging Flyvbjerg–Petersen ; jamais le SEM naïf sur des frames
  corrélées⟩.
- **Inter-réplicat** : ⟨différence appariée same-seed → Δ moyen, SEM, t apparié, |δ|/σ_δ⟩.
- **Puissance** : ⟨n ≈ 7,85·(σ_δ/δ)² ; démarrer à ⟨n₀⟩ réplicats, mesurer σ_δ (l'inconnue),
  n'ajouter que si |δ|/σ_δ < 2⟩.

**Garde-fou de magnitude.** ⟨Repère physique attendu (ordre de grandeur crédible) ; un effet ~10×
plus grand trahit probablement un artefact → **signaler, pas moyenner**.⟩

## 8. Contrôles OBLIGATOIRES (figés — pas des checks post-hoc)
- 🔴 **Contrôle n°1 — ⟨biais systématique du potentiel⟩** : ⟨comment on le mesure sur la branche
  référence et on le soustrait ; seuil de fiabilité⟩.
- 🔴 **Contrôle n°2 — ⟨couplage entre deux observables⟩** : ⟨comment on décompose le signal en part
  expliquée + excès, et pourquoi on ne compte pas deux confirmations non indépendantes⟩.

## 9. Garde-fou de convergence (mode d'échec connu)
⟨Critère dur — p. ex. `converged==True` ET `fmax ≤ 1e-3 eV/Å` sur chaque relaxation ; toute frame
non convergée invalide le run.⟩

## 10. Plan d'exécution étagé & coût
| Étape | Contenu | Coût estimé | Livrable / porte de décision |
|---|---|---|---|
| 0. Smoke | ⟨plomberie, 1 réplicat⟩ | ⟨…⟩ | ⟨décision de réglage verrouillée⟩ |
| A. Cœur | ⟨point prioritaire × n₀⟩ | ⟨…⟩ | ⟨go/no-go + σ_δ mesuré⟩ |
| B. Ladder | ⟨…⟩ | ⟨…⟩ | ⟨courbe dose-réponse⟩ |

## 11. Arbre de décision (figé)
⟨Les branches : signal robuste ? contrôle n°1 passé ? excès du contrôle n°2 survit ? magnitude
crédible ? → conclusion / signalement / réplicats supplémentaires.⟩

## 12. Réserves consignées & journal des déviations
- (a) ⟨aucun paramètre absolu revendiqué⟩ ; (b) ⟨tout nombre est apparié ou étiqueté exploratoire⟩ ;
  (c) ⟨le biais du potentiel est quantifié et soustrait⟩.
- **PS-1 (date)** : ⟨résultat du smoke / déviation⟩.
- **PS-2 (date)** : ⟨…⟩.
