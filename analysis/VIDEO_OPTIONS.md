# Rendu vidéo des trajectoires — toutes les options

Référence des réglages du script [make_melt_quench_video.py](make_melt_quench_video.py)
(rendu OVITO headless, MP4 + GIF). Le script tourne dans l'env conda **`ovito`** isolé.

## Lancer

```bash
# depuis la racine du repo, dans WSL2
conda run -n ovito python analysis/make_melt_quench_video.py [options]
# (QT_QPA_PLATFORM=offscreen est posé automatiquement par le script)
```

Sans option, produit `figures/animations/sorbitol_melt_quench_ovito.mp4` **et** `.gif`
(900×900, vue iso, boîte dessinée, H visibles, occlusion ambiante + ombres,
puis une **vue tournante 360°** du verre final).

## MP4 vs GIF — lequel pour quoi

| | MP4 | GIF |
|---|---|---|
| **Pause / retour / image-par-image** | ✅ (n'importe quel lecteur) | ❌ (boucle en continu) |
| **Qualité à résolution égale** | nettement meilleure | dégradée (palette 256 couleurs) |
| **Poids** | petit (~1–3 Mo) | lourd (~5–10 Mo) |
| **Joué en ligne dans le Markdown GitHub** | ❌ (lien seulement) | ✅ (autoplay inline) |

→ On garde le **GIF pour l'aperçu inline** dans le cahier, et le **MP4 comme version
haute qualité avec pause** (à ouvrir dans un lecteur).

## Toutes les options

### Format & sortie
| Option | Défaut | Effet |
|---|---|---|
| `--fmt {mp4,gif,both}` | `both` | quoi encoder |
| `--out CHEMIN` | `figures/animations/sorbitol_melt_quench_ovito` | chemin **sans extension** |
| `--fps N` | `20` | images/seconde |
| `--crf N` | `18` | qualité x264 (plus bas = meilleur, 18–23) |
| `--gif-width N` | `620` | largeur du GIF (sous-échantillonné pour rester léger) |
| `--gif-stride N` | `1` | garde 1 image du GIF sur N (**allège le GIF**, sans toucher au MP4) |

### Résolution
| Option | Défaut | Effet |
|---|---|---|
| `--width N` `--height N` | `900` `900` | résolution du rendu (px). 1200–1600 possible (plus lent). |

### Caméra & mouvement
| Option | Défaut | Effet |
|---|---|---|
| `--view {iso,corner,front,side,top}` | `iso` | angle de vue prédéfini |
| `--camera-dir "x,y,z"` | — | direction de caméra custom (surcharge `--view`) |
| `--orbit DEG` | `360` | **vue tournante** : orbite de DEG° autour du verre final (`0` = aucune) |
| `--orbit-frames N` | `48` | fluidité de la rotation |

> **« Bouger la boîte » soi-même** : une vidéo ne se manipule pas. Deux vraies voies :
> 1. **OVITO desktop (Windows)** — rotation/zoom/pause libres. Exporter la scène avec
>    `--export-extxyz figures/mq_frames.extxyz`, puis ouvrir ce fichier dans l'appli OVITO.
> 2. **nglview** dans un notebook Jupyter — widget 3D interactif inline
>    (`import nglview; nglview.show_asetraj(traj)`).

### Apparence — boîte, atomes, liaisons
| Option | Défaut | Effet |
|---|---|---|
| `--cell-width Å` | `0.6` | **épaisseur des arêtes de la boîte** (mettre `0.3` plus fin, `1.0` plus épais) |
| `--cell-color "r,g,b"` | `0.55,0.55,0.62` | couleur de la boîte (0–1) |
| `--hydrogens {show,hide}` | `show` | **afficher/masquer les H** (masquer = squelette C/O, plus lisible/rapide) |
| `--no-bonds` | (liaisons ON) | supprimer les liaisons chimiques |
| `--bond-width Å` | `0.16` | épaisseur des liaisons |
| `--bond-cutoff Å` | `1.75` | distance max d'une liaison (au-dessus de l'intermol. O···O ≈ 2.8) |
| `--radius-scale F` | `1.0` | grossir/réduire toutes les sphères (`0.7` = plus fin, `1.3` = plus gros) |

### Style & moteur de rendu
| Option | Défaut | Effet |
|---|---|---|
| `--style {dark,light}` | `dark` | fond sombre ou clair (ajuste aussi la couleur du texte) |
| `--background "r,g,b"` | selon style | couleur de fond custom |
| `--renderer {tachyon,ospray,opengl}` | `tachyon` | moteur : **tachyon** (ray-tracing CPU, headless OK) / **ospray** (CPU, très beau) / **opengl** (rapide mais nécessite un contexte GL, peut échouer en headless) |
| `--ao-samples N` | `12` | qualité de l'occlusion ambiante (ospray) |
| `--no-ao` | (AO ON) | désactiver l'occlusion ambiante (plus rapide, plus plat) |
| `--no-shadows` | (ombres ON) | désactiver les ombres |

### Contenu de l'animation
| Option | Défaut | Effet |
|---|---|---|
| `--melt-stride N` | `4` | garde 1 image de fusion sur N (plus petit = plus fluide, plus long) |
| `--hold N` | `6` | images fixes sur le verre final avant l'orbite |
| `--melt-traj CHEMIN` | `runs/phase3/sorbitol_melt_npt.traj` | trajectoire de fusion |
| `--quench-traj CHEMIN` | `runs/phase3c/sorbitol_quench_r20.traj` | trajectoire de trempe (essayer `_r5`…`_r200` pour d'autres vitesses) |
| `--export-extxyz CHEMIN` | — | exporte aussi les images en extXYZ (pour OVITO desktop) |
| `--no-resume` | (reprise ON) | force le re-rendu (par défaut, saute les images déjà rendues) |

## Exemples

```bash
# MP4 seul, très haute résolution, fond clair, boîte fine, sans orbite
conda run -n ovito python analysis/make_melt_quench_video.py \
  --fmt mp4 --width 1440 --height 1440 --style light --cell-width 0.3 --orbit 0

# squelette C/O (H masqués), vue de face, liaisons épaisses
conda run -n ovito python analysis/make_melt_quench_video.py \
  --hydrogens hide --view front --bond-width 0.22

# trempe la plus lente (verre le plus profond) + export pour OVITO desktop
conda run -n ovito python analysis/make_melt_quench_video.py \
  --quench-traj runs/phase3c/sorbitol_quench_r5.traj \
  --export-extxyz figures/mq_frames.extxyz

# aperçu rapide et léger (basse qualité, sans ombres/AO)
conda run -n ovito python analysis/make_melt_quench_video.py \
  --fmt gif --width 480 --height 480 --no-ao --no-shadows --orbit 0
```

## Notes de performance
Le ray-tracing Tachyon coûte ~0,5 s/image à 620 px, ~1–2 s/image à 900 px (416 atomes,
liaisons, AO+ombres). Le rendu est **résumable** (relancer reprend les images manquantes) ;
chaque combinaison d'options a son propre cache (`/tmp/mq_ovito/<tag>/`). Les rendus lourds
(≥1200 px, `--melt-stride 1`) sont à lancer en arrière-plan.
