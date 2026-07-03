# Pourquoi une échelle de vitesse de trempe n'extrapole pas jusqu'au Tg expérimental sur une station MLIP mono-GPU — et ce qu'elle mesure quand même

*Note méthodologique — projet « MD des solides pharmaceutiques amorphes ». Sorbitol, MACE-OFF medium,
RTX 4080 (16 Go). Rédigée comme brouillon de chapitre d'introduction de thèse.*

## Résumé

On a produit un verre de sorbitol par trempe (*melt-quench*) et tenté la stratégie canonique pour
retrouver la température de transition vitreuse expérimentale : tremper à plusieurs vitesses, ajuster
Tg(vitesse), extrapoler à la vitesse de laboratoire (~10 K/min). **L'extrapolation échoue** — non pas
par erreur de méthode, mais parce qu'elle est *dominée par le bruit* à la taille et au budget d'une
station mono-GPU. Nous quantifions ce bruit à **±95 K** (écart-type sur 8 graines indépendantes) et
montrons qu'il engloutit la pente de vitesse (~50 K/décade). Nous soutenons que c'est un **résultat**,
pas un échec : il délimite précisément ce que la MD-MLIP sur ce matériel peut revendiquer (structure,
énergétique, thermodynamique, différentiels appariés) et ce qu'elle ne peut pas (Tg/τα/D absolus).

## 1. La promesse de l'échelle de vitesse

La MD force des vitesses de trempe ~10¹⁴ fois plus rapides que l'expérience (K/ps vs K/s), ce qui
surélève le Tg *apparent*. L'idée classique : mesurer Tg à plusieurs vitesses accessibles, poser un
modèle Tg(*q*) (log-linéaire, ou une saturation de type VFT), et extrapoler jusqu'à *q* expérimental.
Si le modèle est bon, l'extrapolation devrait pointer le Tg réel du sorbitol (~270 K).

## 2. Dispositif

- **Système** : sorbitol (C₆H₁₄O₆), 16 molécules / 416 atomes, boîte cubique périodique. La boîte est
  structurellement suffisante — le g(r) retombe à 1 dès ~3 Å, bien avant L/2 (vérification de taille de
  Phase 3) — *pour la structure*, ce qui ne présume pas de la dynamique.
- **Trempe** : NPT par paliers de 10 K de 500 K à 150 K, six vitesses (200, 100, 50, 20, 10, 5 K/ps).
- **Estimation de Tg** : intersection des ajustements linéaires des branches liquide et verre sur les
  courbes énergie–T et densité–T, avec garde-fous (bornes de plateau, contraste de pente) qui *refusent*
  un kink instable plutôt que de rendre un nombre absurde.
- **Filtre d'équilibration** : les vitesses ≥ 50 K/ps ont un temps de séjour par palier < 0,3 ps ; le
  thermostat n'y tient même pas la consigne. Elles sont **exclues** (sous-équilibrées). Il ne reste que
  20/10/5 K/ps pour l'ajustement.

## 3. Le résultat négatif

Sur le sous-ensemble fiable, la pente est réelle et monotone : **~50 K/décade (R² ≈ 0,89)**. Mais
l'extrapolation à la vitesse expérimentale **n'épingle pas** 270 K :

- ajustement VFT sur l'énergie → **366 K** (soit **+96 K** vs expérience) ;
- ajustement VFT sur la densité → **178 K** (soit **−92 K**) ;
- les extrapolations linéaires sont non physiques (Tg < 0 K sur ~14 décades).

Les deux observables encadrent la vérité sans la toucher : le 270 K expérimental flotte *entre* elles,
non contraint.

![Tg vs vitesse de trempe : la tendance existe, mais la bande de bruit ±95 K l'engloutit.](../figures/synthese/tg_rate_seedscatter_fused.png)

## 4. Pourquoi : le bruit, pas la fenêtre de vitesse

La cause n'est pas la plage de vitesses trop étroite — c'est que **chaque point de Tg est lui-même très
incertain**. Nous l'avons mesuré directement en refaisant *la même* trempe (20 K/ps) avec 8 graines RNG
différentes (donc 8 jeux de vitesses initiales) :

- énergie-Tg = **341 ± 95 K** (écart-type), plage **202–482 K** ;
- densité-Tg = **301 ± 70 K**.

Autrement dit, **une seule trempe de 416 atomes place Tg n'importe où dans 200–480 K**. Une bande de
±95 K posée sur le graphe Tg(*q*) recouvre entièrement la pente de ~50 K/décade : le signal de vitesse
est plus petit que la barre d'erreur d'un point. Trois causes se conjuguent :

1. **Taille finie** : 16 molécules ne peuvent pas échantillonner la transition coopérative ; la longueur
   de corrélation dynamique près de Tg dépasse la boîte.
2. **Graine unique** : sans moyenne sur réplicats, on lit une réalisation d'un processus large. La
   littérature (JCTC 2025) prévoit un IC 95 % de ~55–60 K par run isolé, ∝ 1/√N — cohérent avec nos ±95 K.
3. **Ajustement fragile** : un Tg par intersection de deux droites est instable quand la courbe
   enthalpique est quasi linéaire et bruitée sur 416 atomes.

À cela s'ajoute un mur *de principe* : la MD directe ne couvre que ~5 des ~15 décades de ralentissement
qui séparent le liquide du verre. Le Tg expérimental (τα = 100 s) est ~10 décades au-delà de toute
fenêtre MD — inaccessible à *n'importe quel* potentiel sur *n'importe quelle* machine par simulation
brute. La vitesse GPU n'y change rien.

## 5. Ce qui survit : la frontière de capacité

Ce diagnostic n'invalide pas la MD-MLIP ; il en délimite le domaine utile. Sur *la même* machine, ce
qui est robuste :

- **Thermodynamique de la transition** : le saut de capacité calorifique ΔCp = **0,89 ± 0,10 J/g/K**
  reproduit la valeur expérimentale du sorbitol. Pourquoi ça marche alors que Tg échoue ? Parce que ΔCp
  est une **différence de deux pentes bien échantillonnées** → le bruit s'annule, contrairement à la
  localisation d'un point d'intersection.
- **Structure** : g(r), S(q), q6 de Steinhardt classent le verre comme amorphe sans ambiguïté (8/8) ;
  la géométrie locale est excellente (O···O = 2,84 Å = valeur expérimentale).
- **Réponse en pression** : le module de compressibilité B₀ du paracétamol tombe à **11,6 GPa**, pile sur
  la référence.
- **Différentiels appariés same-seed** : là où un biais commun (sur-densification de MACE) contamine une
  observable, une différence traité − référence à graine identique l'annule au premier ordre.

![Frontière de capacité : observables fiables vs hors de portée.](../figures/synthese/capability_frontier.png)

## 6. Implications

- **Pour la dynamique quantitative** (Tg, τα, D, fragilité) : il faut soit un **champ de forces
  classique** (100–1000× plus rapide → 1000+ molécules × 100s de ns × ≥ 10 graines, faisable sur GPU),
  soit du **HPC**, soit une **théorie** (ECNLE) prenant la structure statique de la MD en entrée pour
  prédire τα sur ~14 décades. La simulation brute n'est pas la bonne voie.
- **Pour ce projet** : la station sert à apprendre le pipeline et à mesurer *ce qui est mesurable*
  (structure, énergétique, différentiels appariés sous pression). La dynamique quantitative est
  explicitement reportée au HPC / classique — aligné avec l'accès HPC prévu en thèse.

## 7. Conclusion

L'échec de l'extrapolation de Tg est un résultat **positif** au sens épistémique : il transforme « la MD
donne un Tg bruité » en une frontière nette entre le fiable et l'inaccessible, et il justifie la
discipline méthodologique du reste du projet (différentiels appariés, portes de validation known-answer,
anti-overclaim). Un chiffre qu'on ne peut pas défendre honnêtement vaut moins qu'un « non » bien étayé.

---

*Chiffres régénérables : [`RESULTS.md`](../RESULTS.md) · [`docs/benchmark.md`](benchmark.md) ·
[Atlas des verdicts](index.html) (H8 réfutée, H9 confirmée, H11 réfutée, H12 confirmée). Données :
`runs/phase3c/sorbitol_tg_extrapolation.json`, `runs/phase3e/sorbitol_seed_scatter.json`.*
