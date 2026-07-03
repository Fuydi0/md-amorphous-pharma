# MD of Amorphous Pharmaceutical Solids

Personal learning + prototyping lab for **molecular dynamics (MD) with
machine-learned interatomic potentials (MLIPs)**, targeting **amorphous (glassy)
organic pharmaceutical solids**. The goal is to build, phase by phase, a pipeline
that goes from a single molecule to a melt-quenched amorphous solid under
pressure. See [CLAUDE.md](CLAUDE.md) for the full project brief, hardware
constraints, and conventions.

> **Lab notebook.** [CAHIER_DE_LABORATOIRE.md](CAHIER_DE_LABORATOIRE.md) (in
> French) is the running narrative record: what we did, what we thought, every
> hypothesis posed and how it was resolved, phase by phase — the place to start
> for the reasoning behind the results.

> 🔗 **Atlas des verdicts (en ligne) :**
> **<https://fuydi0.github.io/md-amorphous-pharma/docs/index.html>** — page
> interactive des 21 hypothèses. GitHub affiche le `.html` en source brut dans
> le dépôt ; **ce lien GitHub Pages est la version réellement rendue.**

## Explorer / Explore

| Livrable | Quoi |
|---|---|
| [Atlas des verdicts](https://fuydi0.github.io/md-amorphous-pharma/docs/index.html) | les 21 hypothèses en page interactive (11 confirmées · 8 réfutées · 2 nuancées) — [source](docs/index.html) |
| [Table de benchmark](docs/benchmark.md) | MACE-OFF vs expérience vs verdict, valeurs lues des JSON |
| [RESULTS.md](RESULTS.md) | « papier exécutable » : résultats régénérés depuis les JSON |
| [Note résultats négatifs](docs/negative_results_note.md) | pourquoi l'extrapolation de Tg échoue, et ce qui survit |
| [Frontière de capacité](figures/synthese/capability_frontier.png) | ce que la MD-MLIP peut / ne peut pas mesurer ici |
| [Capsule de reproductibilité](reproduce/README.md) | provenance + `pytest` known-answer gates (`pytest -q`) |
| [Gabarit de pré-enregistrement](PREREGISTRATION_TEMPLATE.md) | pré-enregistrer une simulation |

Tout se régénère sans GPU : `bash reproduce/run_all.sh cpu-all`.

> **GitHub Pages.** Le site est **en ligne** : <https://fuydi0.github.io/md-amorphous-pharma/>
> (Atlas à `/docs/index.html`). Il sert depuis la **racine** du dépôt (branche `main`, dossier `/`)
> pour que [`docs/index.html`](docs/index.html) trouve `../figures/…`. Le MP4 n'est pas joué en ligne
> dans le Markdown (lien seulement) ; les GIF, si.

Runs on a single workstation: **RTX 4080 Super (16 GB VRAM)**, Ryzen 9800X3D,
32 GB RAM. VRAM is the binding constraint — keep systems to a few thousand atoms
max with MACE.

## Stack

| Layer | Choice |
|-------|--------|
| OS | Windows 11 host + **WSL2 (Ubuntu 24.04)** — all simulation runs inside WSL2 |
| Potential | **MACE-OFF** (`mace-torch`), pretrained for organic molecules |
| Orchestration | **ASE** (Atomic Simulation Environment) |
| Backend | **PyTorch** (CUDA 13.0 / `cu130` wheels) |
| Analysis | numpy, matplotlib; **OVITO** for trajectory viz |

## Setup (one time)

### 1. Install WSL2 + Ubuntu (Windows side, needs admin + reboot)

In an **elevated** PowerShell / Windows Terminal:

```powershell
wsl --install
```

Reboot when prompted. On first launch of Ubuntu, create a UNIX username +
password (independent of Windows; the password is for `sudo`).

> **GPU note:** the Windows NVIDIA driver (591.86 here) is the *only* driver
> needed — WSL2 stubs `libcuda.so` from it. **Never install a Linux NVIDIA
> driver or the full CUDA Toolkit inside WSL2**; that breaks GPU passthrough.

### 2. Install the Python stack (inside WSL2, no sudo needed)

`scripts/setup_wsl.sh` installs Miniforge → conda env `md` (Python 3.11) →
PyTorch (cu130) → `mace-torch` + `ase`, then smoke-tests an H2O energy on the
GPU. It is idempotent. From an Ubuntu shell:

```bash
# strip any CRLF (file lives on the Windows filesystem) and run from $HOME
tr -d '\r' < "/mnt/c/Users/timoc/Documents/MD of Amorphous Pharmaceutical Solids/scripts/setup_wsl.sh" > ~/setup_wsl.sh
bash ~/setup_wsl.sh
```

Verified install commands (as of 2026-06-29): PyTorch 2.12.x ships `cu126 /
cu130 / cu132` wheels — `cu128` was removed in 2.12, so use **`cu130`**.
`mace-torch` is 0.3.16; the package is `mace-torch` (not the unrelated `mace`).

## Running Phase 0 (sanity check)

```bash
conda activate md
cd "/mnt/c/Users/timoc/Documents/MD of Amorphous Pharmaceutical Solids"
python scripts/phase0_sanity_check.py
```

Prints the environment (torch/CUDA/GPU), loads MACE-OFF medium on the GPU,
computes H2O energy + forces, and saves `runs/phase0/phase0_result.json`. If it
prints an energy with CUDA available, the whole chain works.

> **Where the repo lives:** for Phase 0 it is fine to run from `/mnt/c` (I/O is
> negligible). For trajectory-heavy phases (2+), move the repo into the WSL2
> Linux filesystem (`~/md-amorphous`) and edit via VS Code **Remote-WSL** — the
> `/mnt/c` 9p filesystem is slow for heavy I/O.

## Project structure

```
src/mdtools/   reusable, typed helpers (environment, potentials, seeds, io)
scripts/       thin executables (setup_wsl.sh, phase0_sanity_check.py)
structures/    input structures (.cif, .xyz, .pdb)
notebooks/     interactive exploration
analysis/      analysis scripts/notebooks
runs/          simulation outputs (gitignored)
figures/       generated plots
```

## Roadmap

- [x] **Phase 0** — Setup & sanity check (env + CUDA + MACE-OFF on H2O). ✓ *Done 2026-06-29.*
- [x] **Phase 1** — Single molecule + geometry optimization. ✓ *Done 2026-06-30 (paracetamol).*
- [x] **Phase 2** — Molecular crystal MD (NVT → NPT). ✓ *Done 2026-06-30 (paracetamol form I; static structure reproduced to <0.1%, thermal-expansion caveat noted).*
- [x] **Phase 3** — Melt-quench → amorphous solid. ✓ *Done 2026-06-30 (sorbitol glass; Tg≈291-362 K @ 40 K/ps).*
- [ ] **Phase 4** — Structural analysis (RDF, density).
- [ ] **Phase 5** — Pressure effect (thesis link).

## Later: cuEquivariance acceleration (deferred)

Optional inference speedup, only worth it past a few thousand atoms. Because
torch is on CUDA 13, use the **cu13** ops wheel (mace-torch 0.3.16 has no
`cueq-cuda-13` extra yet, so install manually), then `enable_cueq=True`:

```bash
pip install cuequivariance cuequivariance-torch cuequivariance-ops-torch-cu13
python -c "import cuequivariance_ops_torch; print('cueq ops OK')"
```

Validate it gives the same energy as the plain backend before trusting it.

## License note

The `mace-torch` **code** is MIT, but the **MACE-OFF model weights** are under
the Academic Software License (ASL) — academic/research use only, no commercial
use. Fine for this PhD work.
