# Capsule de reproductibilité

Ce dossier rassemble de quoi **rejouer et vérifier** le projet : la provenance des résultats,
l'ordre d'exécution des phases, et la suite de tests qui prouve que le code d'analyse est correct
*avant* qu'on fasse confiance au moindre nombre.

## 1. Environnement

Station : Windows 11 + **WSL2 (Ubuntu 24.04)**, RTX 4080 SUPER (16 Go), Ryzen 9800X3D, 32 Go RAM.
Env conda `md` (Python 3.11) : `torch 2.12.1+cu130`, `mace-torch 0.3.16`, `ase 3.29.0`
(+ `numpy`, `matplotlib`, `freud`, `MDAnalysis`, `packmol`). Installation idempotente :

```bash
bash scripts/setup_wsl.sh          # crée l'env md + PyTorch cu130 + mace-torch + ase
conda activate md
```

Env séparé `ovito` (visualisation, isolé de `md`) : voir `analysis/VIDEO_OPTIONS.md`.

## 2. Graines & configuration

- Graine par défaut : **1234**. Seed-scatter et Phase 5 : **1001–1008**.
- La configuration complète (T, P, pas, steps, modèle, dtype, cueq) est **sauvée dans le JSON de
  chaque run** (`runs/phaseN/*.json`) — c'est la règle « save config alongside every output ».
- Provenance figée (potentiel, cutoff, dtype, versions, hachages) : `reproduce/MANIFEST.json`,
  régénérée par `python reproduce/make_manifest.py`.

> **Caveat de reproductibilité MD.** La MD est chaotique : deux runs à graine identique ne sont pas
> bit-à-bit reproductibles (ordre d'accumulation GPU, non-déterminisme CUDA). Les **grandeurs
> moyennées** (densité, e_IS, ΔCp) le sont à leur barre d'erreur près ; le **Tg d'un run isolé** ne
> l'est pas (bruit ±95 K — c'est le résultat H9, pas un défaut de repro).

## 3. Ordre d'exécution

Orchestration documentée dans [`run_all.sh`](run_all.sh) (chaque étape est un « stage ») :

```bash
bash reproduce/run_all.sh help          # liste les stages
bash reproduce/run_all.sh cpu-all       # tout ce qui ne demande pas le GPU
bash reproduce/run_all.sh phase3c       # une phase GPU (ici ~11 h, à lancer de nuit)
```

Coûts indicatifs : Phase 3c (échelle de trempe) ~11 h, Phase 3e (8 seeds) ~13 h, Phase 5 cœur
~1,5 jour-GPU avec cueq. Ne pas lancer les phases GPU « à l'aveugle ».

## 4. Portes de validation (la preuve que l'analyse est correcte)

Chaque instrument d'analyse retrouve d'abord un **nombre connu d'avance** (D d'une marche aléatoire,
q6 = 0,575 d'un cristal FCC, τ/β d'une courbe KWW synthétique, gonflement du SEM par block-averaging
sur un AR(1)…). **Tant que ce n'est pas tout vert, aucun instrument ne sert à une conclusion.**

```bash
pytest -q                               # suite CI (CPU) — tests/test_validation_gates.py
python scripts/phase4_validate.py       # même chose en script auto-porté (+ rapport JSON)
python scripts/phase4_validate.py --eis # + calibration e_IS (GPU/MACE, opt-in)
```

Les tests **ANALYTIC** (entrées synthétiques) tournent partout ; les tests **DATA** lisent les
instantanés `runs/` et se *skippent* automatiquement si ces fichiers sont absents.

## 5. Régénérer les produits dérivés (sans GPU)

```bash
bash reproduce/run_all.sh results       # RESULTS.md régénéré depuis les JSON (papier exécutable)
bash reproduce/run_all.sh figures       # figures matplotlib
bash reproduce/run_all.sh benchmark     # docs/benchmark.md
bash reproduce/run_all.sh atlas         # docs/index.html (Atlas des verdicts, avec validation des liens)
bash reproduce/run_all.sh manifest      # reproduce/MANIFEST.json
```
