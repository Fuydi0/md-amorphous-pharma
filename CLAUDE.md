# CLAUDE.md — MD of Amorphous Pharmaceutical Solids

## Purpose

Personal learning + prototyping lab for **molecular dynamics (MD) with machine-learned interatomic potentials (MLIPs)**, focused on **amorphous (glassy) organic pharmaceutical solids**. Goal: build, phase by phase, a working pipeline that goes from a single molecule to a melt-quenched amorphous solid under pressure, while learning the underlying MD physics along the way.

This runs on a single workstation, not a cluster. It is a training ground before getting access to HPC resources at Strathclyde (PhD starting Oct 2026 on accelerating structural relaxation in amorphous solids via pressure-treatment).

## Who I'm working with

- **Background:** pharmaceutical engineer, strong in Python / ML / scikit-learn / data analysis.
- **Beginner in:** molecular dynamics, atomistic simulation, statistical-mechanics concepts (ensembles, thermostats, barostats, RDF, etc.).
- **Implication:** explain MD/physics concepts when they first appear (clearly, no condescension). Move fast on Python — no need to explain basics there.
- **Style:** direct, concise but technically deep when it helps. No flattery, no hedging. State assumptions inline.

## Hardware constraints (read this before scaling anything)

- **GPU:** NVIDIA RTX 4080 Super, **16 GB VRAM**. CPU: Ryzen 9800X3D (8 cores). 32 GB system RAM.
- **VRAM is the binding constraint.** MACE is memory-hungry: on a 32 GB GPU it caps around ~10k atoms. On 16 GB, **keep systems to a few thousand atoms max**. Start in the hundreds.
- **Time scale is the other constraint.** MLIPs are accurate but slow vs classical force fields, so accessible simulation times are short (ns, not µs). Glass relaxation is intrinsically slow — interpret quench rates and relaxation results with this in mind (see Gotchas).
- A consumer RTX card is genuinely competitive with datacenter GPUs for MD (FP32 mixed precision, clock-bound). The limit here is atom count and wall-clock, not raw capability.

## OS / environment

- Assume **Windows host + WSL2 (Ubuntu)**. Do all simulation work inside WSL2. The 4080 is accessible from WSL2 via the NVIDIA Windows driver (no separate Linux driver install).
- Verify GPU is visible from WSL2 (`nvidia-smi`) before debugging anything CUDA-related.

## Tech stack

- **Python** (3.10+)
- **ASE** (Atomic Simulation Environment) — orchestration, MD drivers, I/O, analysis
- **MACE** (`mace-torch`) + **MACE-OFF** pretrained model — the interatomic potential. MACE-OFF is purpose-built for organic molecules (elements H, C, N, O, F, P, S, Cl, Br, I) and handles molecular crystals and liquids.
- **PyTorch** (CUDA 12.x build) — backend
- **cuEquivariance** — optional CUDA inference acceleration for MACE (enable once the basics work)
- **numpy / matplotlib** — analysis + plotting
- **OVITO** — trajectory visualization (GUI on Windows side is fine)
- Optional later: **RDKit** (build molecules from SMILES), **LAMMPS** or **OpenMM** (faster MD engines if/when needed)

## Environment setup

Use a dedicated conda env (Miniforge recommended — conda-forge handles scientific binaries cleanly). Install order matters: **PyTorch with CUDA first**, then MACE.

```bash
# 1. Create + activate env
conda create -n md python=3.11
conda activate md

# 2. Install PyTorch with CUDA 12.x support
#    Get the exact command from https://pytorch.org/get-started/locally/
#    (the cuXXX tag changes over time — pick the current CUDA 12 wheel)
#    Then VERIFY before going further:
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# must print True

# 3. Install MACE + ASE
pip install --upgrade mace-torch ase

# 4. (Later, after basics work) CUDA acceleration for MACE inference
pip install cuequivariance cuequivariance-torch cuequivariance-ops-torch-cu12
```

> Note: there is an unrelated PyPI package literally named `mace`. The correct one is **`mace-torch`**.

## Minimal working example (the Phase 0 target)

```python
from mace.calculators import mace_off
from ase import build

atoms = build.molecule("H2O")
calc = mace_off(model="medium", device="cuda", default_dtype="float32")
atoms.calc = calc
print(atoms.get_potential_energy())  # eV
```

If this prints an energy on the GPU, the whole chain works. MACE-OFF model sizes: `small`, `medium`, `large`. Start with `medium`; drop to `small` if VRAM is tight, go `large` only if accuracy demands it and the system is small.

## Project structure

```
md-amorphous/
├── CLAUDE.md            # this file
├── README.md
├── environment.yml      # reproducible env
├── structures/          # input structures (.cif, .xyz, .pdb)
├── src/mdtools/         # reusable code: loaders, MD setup, analysis helpers (pure functions)
├── scripts/             # thin executable scripts that call src/
├── notebooks/           # interactive exploration
├── analysis/            # analysis scripts + notebooks
├── runs/                # simulation outputs: trajectories, logs (gitignored)
└── figures/             # generated plots
```

Keep logic in `src/mdtools/` and keep scripts thin (parse args, call functions, save outputs). This makes phases reusable instead of copy-pasted.

## Roadmap (update status as we go)

- [x] **Phase 0 — Setup & sanity check.** Env + CUDA visible, MACE-OFF loads, energy computed on H2O on GPU. *(Done 2026-06-29: WSL2 Ubuntu, env `md`, torch 2.12.1+cu130, mace-torch 0.3.16; H2O = -2081.12 eV on RTX 4080 SUPER.)*
- [x] **Phase 1 — Single molecule + geometry optimization.** Load a small pharma molecule (paracetamol / aspirin) from SMILES or file, relax geometry with MACE-OFF, sanity-check against known geometry. *(Done 2026-06-30: paracetamol C8H9NO2 from SMILES via RDKit, float64 BFGS → fmax<0.01 in 29 steps/2.9 s; bond lengths within ±0.017 Å of reference.)*
- [x] **Phase 2 — Molecular crystal MD.** Load a real crystal (CIF from CSD/COD), run NVT then NPT at ~300 K, confirm the lattice stays stable. First encounter with ensembles / thermostat / barostat. *(Done 2026-06-30: paracetamol form I, COD 2007205, 2x2x1 supercell=320 atoms; NVT(Langevin)+NPT(Berendsen) stable at 300 K. 0 K cell relax reproduces expt density to <0.1%; but 300 K NPT densifies ~1% (thermal-expansion caveat — see memory). Phase 2.5 (rigorous MTK barostat, `IsotropicMTKNPT`) confirmed the densification is a real MACE property, not a barostat artifact; `run_npt_mtk` is ready for Phase 3.)*
- [x] **Phase 3 — Melt-quench → amorphous solid.** Heat to melt, cool rapidly to vitrify, obtain a glass. Canonical glass-formation workflow; the core of the project. *(Done 2026-06-30: sorbitol, 16 molecules/416 atoms via Packmol → melt+equilibrate liquid @500 K (ρ≈1.355) → quench 500→150 K @40 K/ps → glass ρ≈1.45@150 K, no crystallization. Tg≈291 K (energy-T, clean) / 362 K (density-T, noisy); rate-elevated vs expt ~270 K. Energy-T > density-T for Tg on small systems.)*
- [x] **Phase 3.5 — Cooling-rate ladder + Tg extrapolation.** Quenched the same liquid at 200,100,50,20,10,5 K/ps, fit Tg(rate), tried to extrapolate to the experimental rate. Tooling: `src/mdtools/tg.py` (hardened `estimate_tg` with bounds+slope-contrast, linear-log fit, numpy VFT-saturation fit), `scripts/phase3c_quench_ladder.py` (ladder), `scripts/phase3d_fit_tg_rate.py` (offline re-extract+fit from raw CSVs). *(Done 2026-07-01. **Honest outcome: the rate effect is real but NOT quantitatively usable here.** Fast rates (≥50 K/ps) under-equilibrate (plateau hold <0.2 ps → excluded). Reliable subset (20/10/5 K/ps) is monotone — energy-Tg 404/380/375 K, slope ~50 K/dec (R²0.89) — BUT an independent run (Phase 3b, 40 K/ps) re-extracted with the same estimator gives energy-Tg 291 K, off the ladder by ~113 K → true per-quench Tg scatter is ~±100 K at 416 atoms. So the slope is not robust and extrapolation to 10 K/min fails: energy-VFT→366 K (+96), density-VFT→~178 K (−92); expt 270 K falls between the observables, unpinned. **Dominant limitation is NOISE (finite size + single seed + fragile kink fit), not the rate window.** Real fix = bigger system + seed-averaging + dynamical Tg (τα=100 s) = HPC. Measured ~142 ms/step overnight, up to ~840 ms/step under daytime contention; r5 alone took 13.9 h. Fixed latent bug: `run_quench`'s `if traj:` was falsy on an empty `TrajectoryWriter` so quench trajectories were never written — now `if traj is not None:`.)*
- [ ] **Phase 4 — Structural analysis.** Radial distribution function, density, quantitative amorphous-vs-crystalline discrimination.
- [ ] **Phase 5 — Pressure effect (thesis link).** Apply pressure to the amorphous solid, observe effect on structure and relaxation.

## Coding conventions

- Type hints on functions in `src/`. Docstrings explaining the *physics intent*, not just the code.
- **Units:** ASE uses eV / Å / amu. Be explicit and careful: temperature set via Maxwell-Boltzmann velocity distribution (K), timestep via `ase.units.fs`, pressure via the right ASE unit. Unit mistakes are the most common silent bug.
- Save the **run configuration** (all parameters: T, P, timestep, steps, model, seed) alongside every output for reproducibility.
- Fix and record the **random seed**.
- Log trajectories as ASE `.traj` (or `.xyz`); log thermodynamic quantities (E, T, P, density) over time.

## Gotchas / key technical notes

- **VRAM:** 16 GB → a few thousand atoms max with MACE. Start small and scale up while watching `nvidia-smi`. An out-of-memory crash means shrink the system or the model.
- **default_dtype:** use `float32` on GPU for speed/memory. `float64` is more accurate but heavier; `float32` with MACE-OFF medium is fine to start.
- **Timestep:** with hydrogens present, ~0.5–1.0 fs. Too large → blow-ups.
- **Thermostat / barostat:** use ASE's Langevin (NVT) and an NPT driver (NPT). Equilibrate before collecting data.
- **Quench rate caveat:** experimental quenches are ~K/s; MD forces enormous rates (~K/ps). This is a known physical limitation, not a bug — it shifts the apparent glass transition and structure. Always state the quench rate when reporting results, and treat absolute numbers cautiously.
- **cuEquivariance:** add `enable_cueq=True` to the calculator to accelerate inference once the baseline runs correctly.
- **License:** MACE-OFF is released under an academic software license (ASL). Fine for PhD/research use; not for commercial use.

## How to help me

- Default to building real, runnable files in the repo, not just snippets in chat.
- When a new MD/physics concept appears (ensemble, thermostat, RDF, etc.), give me a short, correct explanation of what it is and why it matters here before using it.
- Flag when a choice trades accuracy for speed/memory, and tell me the cost.
- Keep me honest about what this hardware can and can't do — push back if I try to scale past what's realistic.
