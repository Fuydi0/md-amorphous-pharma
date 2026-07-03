# Papier exécutable — le récit calculatoire

L'idée : **aucun nombre ni figure du rapport n'est tapé à la main** ; tout est *émis par du code*
qui lit les JSON de résultats. « Rendre le papier » = relancer le code. C'est le pont auditable
qui manquait entre les sorties brutes (`runs/*/*.json`) et la prose du cahier — la pièce qu'un
encadrant peut exécuter pour faire confiance à chaque chiffre.

## Ce qui existe déjà

| Brique | Rôle |
|---|---|
| [`analysis/regenerate_results.py`](../analysis/regenerate_results.py) → [`RESULTS.md`](../RESULTS.md) | régénère la **section résultats** avec chaque nombre tiré en direct des JSON + figures embarquées |
| [`analysis/make_benchmark_table.py`](../analysis/make_benchmark_table.py) → [`docs/benchmark.md`](../docs/benchmark.md) | la **table de benchmark** MACE vs expérience, valeurs lues des JSON |
| [`analysis/build_atlas.py`](../analysis/build_atlas.py) → [`docs/index.html`](../docs/index.html) | l'**Atlas des verdicts**, avec vérification que chaque claim pointe vers une figure/JSON existants |
| Les `analysis/fig_*.py` | chaque **figure** régénérée depuis les données, jamais un PNG orphelin |

Tout se relance sans GPU :

```bash
bash reproduce/run_all.sh results     # RESULTS.md
bash reproduce/run_all.sh benchmark   # docs/benchmark.md
bash reproduce/run_all.sh figures     # figures/*.png
bash reproduce/run_all.sh atlas       # docs/index.html
```

## Passer à un vrai document rendu (optionnel)

Pour un HTML/PDF unique « exécutable » façon *computational narrative*, deux voies standard, sans
rien réécrire (elles réutilisent les mêmes JSON et fonctions) :

- **Quarto** — écrire `paper/results.qmd` avec des blocs de code Python (`{python}`) qui appellent
  `analysis/*` et affichent figures + tableaux, puis `quarto render paper/results.qmd`
  (sorties HTML + PDF). Installer : `quarto` (binaire) ; l'exécution des blocs utilise l'env `md`.
- **Jupyter Book** — un `paper/_toc.yml` + notebooks/markdown ; `jupyter-book build paper/`.
  `pip install jupyter-book` (dans `md`).

Aucun des deux n'est sur le chemin critique : `RESULTS.md` remplit déjà le rôle « un-clic
régénère les résultats ». La bascule Quarto/Jupyter Book n'apporte que la mise en page PDF.

> **Note.** À faire une fois le **cœur Phase 5** exécuté (le seul résultat encore en attente) : figer
> alors une version citable et, si besoin, un dépôt archivé (Zenodo/DOI). Archiver maintenant
> figerait un résultat incomplet.
