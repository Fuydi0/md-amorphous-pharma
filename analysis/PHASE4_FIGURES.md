# Phase 4 — jeu de figures explicatives

Ce document accompagne les figures générées par
[analysis/phase4_figures.py](analysis/phase4_figures.py). Le script ne dépend que
des deux fichiers de résultats JSON (`runs/phase4/validation_report.json` et
`runs/phase4/characterization.json`) — **pas de MACE, pas de GPU, pas de
trajectoires**. On peut donc le relancer n'importe quand pour régénérer les
figures :

```bash
python analysis/phase4_figures.py
```

## Rappel : à quoi servait la Phase 4

La Phase 4 n'était pas « lancer une simulation de plus ». C'était **construire une
trousse d'instruments de mesure, calibrer chacun contre une réponse connue, puis
mesurer le verre de sorbitol avec**. Deux scripts :

- `scripts/phase4_validate.py` — les **portes de validation** (chaque instrument
  prouvé sur un cas dont on connaît déjà la réponse). 20/20 vertes (+1 sur GPU).
- `scripts/phase4_characterize.py` — l'**usage réel** sur un ensemble de 8 verres
  indépendants (statique, ~150 K) et sur le liquide à 500 K (dynamique).

---

## Les figures, une par une

### Fig. 1 — Tableau de bord des validations
[figures/phase4/phase4_fig1_validation_scorecard.png](../figures/phase4/phase4_fig1_validation_scorecard.png)

Les 20 portes de validation, groupées par famille d'instrument, chacune avec la
**réponse connue qu'elle a reproduite**. C'est la réponse à « pourquoi devrais-je
faire confiance à ces mesures ? » : parce que chaque outil a d'abord retrouvé un
nombre qu'on connaissait d'avance (un cristal FCC parfait donne q6 = 0,575, une
marche aléatoire de coefficient de diffusion connu est retrouvée à 6 %, etc.).
**Tant que ce n'est pas tout vert, aucun instrument ne sert à une conclusion.**

### Fig. 2 — La fonction g(r), signature amorphe
[figures/phase4/phase4_fig2_gr_annotated.png](../figures/phase4/phase4_fig2_gr_annotated.png)

`g(r)` = « si je me place sur une molécule, quelle probabilité d'en trouver une
autre à distance r, comparé à un gaz parfait ? ».

- **Gauche (atome-atome)** : les grands pics à r < 1,6 Å sont les **liaisons
  chimiques internes** (C–H, C–C, C–O). Au-delà, la courbe **retombe vers 1** avec
  seulement de larges ondulations → **pas d'ordre à longue distance = amorphe**.
  Un cristal, lui, garderait des pics nets jusqu'à grande distance.
- **Droite (centre-de-masse)** : on réduit chaque molécule à son centre de masse
  pour voir l'**empilement moléculaire pur**. Premier voisin ~6,1 Å. Courbe bruitée
  car seulement 16 molécules. La bande = écart-type sur les 8 verres.

### Fig. 3 — Facteur de structure S(q) et l'angle mort de taille finie
[figures/phase4/phase4_fig3_sq_finite_size.png](../figures/phase4/phase4_fig3_sq_finite_size.png)

`S(q)` est la transformée de Fourier de g(r) : **c'est ce que mesure un
diffractomètre**, donc le pont vers l'expérience labo. Verre → halos larges ;
cristal → pics de Bragg fins.

**Piège important** : une boîte de ~15 Å ne peut pas représenter de vecteur d'onde
plus petit que `q_min = 2π/L ≈ 0,43 Å⁻¹`. En dessous, **aucun point de mesure** —
zone rouge = **angle mort**. Ce qui y vit est la structure à grande échelle
`S(q→0)`, pas le premier pic de diffraction. Le pic principal qu'on obtient
(~1,13 Å⁻¹) est marqué **non fiable** (sous-échantillonné, non pondéré ;
expérience ~1,41).

### Fig. 4 — q6 de Steinhardt, le discriminateur cristal / verre
[figures/phase4/phase4_fig4_steinhardt_discriminator.png](../figures/phase4/phase4_fig4_steinhardt_discriminator.png)

Pour chaque molécule, q6 mesure la **symétrie angulaire de la cage de ses
voisins**. Un cristal : q6 **élevé et resserré** (toutes les cages identiques —
FCC ≈ 0,575). Un verre : q6 **bas et large** (chaque cage différente). Le verre de
sorbitol (0,32 ± 0,07) échoue aux deux critères de « cristallinité » → classé
amorphe. **Les 8 verres sont classés amorphes, sans exception.** (Distributions
dessinées à partir des moyenne ± écart-type mesurés.)

### Fig. 5 — MACE sur-densifie le verre
[figures/phase4/phase4_fig5_density_overdensification.png](../figures/phase4/phase4_fig5_density_overdensification.png)

Densité obtenue : **1,488 g/cm³**, soit *au niveau* du cristal (1,49). Or un verre
relaxé devrait être **2–4 % en dessous** (bande verte). C'est un **biais de MACE**
déjà vu en Phase 2 sur le paracétamol, pas un bug de notre code. Dispersion
entre graines ±1,8 % (bruit de taille finie, 16 molécules) → c'est pour ça qu'on
moyenne sur 8 verres. **À suivre comme « contrôle #1 » en Phase 5.**

### Fig. 6 — Pourquoi la dynamique du verre est inaccessible
[figures/phase4/phase4_fig6_dynamics_frozen.png](../figures/phase4/phase4_fig6_dynamics_frozen.png)

Le constat central. Sur le **liquide à 500 K** (bien au-dessus du Tg), 6 ps :

- **Gauche (MSD)** : après 3 ps, une molécule a bougé de 0,68 Å² (√ ≈ 0,8 Å),
  bien moins que la distance à son voisin (~6 Å). Elle est **piégée en cage** ; la
  pente 1 (diffusion vraie) n'est jamais atteinte → **D non mesurable**.
- **Droite (corrélateurs Fs, Q)** : ils plafonnent à ~0,88 / 0,79 et **ne
  franchissent jamais le seuil 1/e** → la **relaxation structurale α n'a pas lieu**
  dans la fenêtre → **τα non mesurable**.

Si même le liquide ne relaxe pas en 6 ps, le **verre à 150 K est totalement figé** à
l'échelle de temps de la MD. **Ce n'est pas un échec du script — c'est le
résultat** de l'étude de faisabilité.

### Fig. 7 — Carte des capacités (la frontière qui dicte la Phase 5)
[figures/phase4/phase4_fig7_capabilities_map.png](../figures/phase4/phase4_fig7_capabilities_map.png)

Résumé de ce que MACE + cette machine **peuvent** mesurer de façon fiable
(structure statique, densité, géométrie, volume libre, énergie du paysage,
thermodynamique) vs ce qui est **hors de portée** (diffusion, τα, Tg dynamique,
relaxation du verre — temps de relaxation ≫ fenêtre MD). **Conséquence pour la
Phase 5 : viser des observables statiques sous pression, pas la dynamique.**

---

## Les 3 conclusions à retenir

1. **C'est bien un verre.** Faisceau concordant : q6 bas et large, 8/8 amorphes,
   g(r) revient à 1 sans pic lointain, S(q) en halos.
2. **La géométrie locale est bonne** (O···O = 2,84 Å = valeur expérimentale), mais
   **MACE sur-densifie** le verre (contrôle à garder en Phase 5).
3. **La dynamique quantitative est inaccessible** en MD-MLIP sur cette machine. Cet
   axe demande des champs de force classiques (grands systèmes, longues durées) ou
   du HPC — voir la note de projet correspondante.
