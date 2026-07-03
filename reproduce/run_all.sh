#!/usr/bin/env bash
# Reproduce the pipeline, phase by phase. Documented orchestration skeleton — NOT a
# blind one-shot: several phases take many GPU-hours (see the wall-clock notes) and are
# meant to be launched deliberately, overnight, with cueq enabled.
#
# Prerequisites: WSL2 + the `md` conda env (see reproduce/README.md and scripts/setup_wsl.sh).
# Run from the repo root inside the `md` env:  bash reproduce/run_all.sh <stage>
#
# Stages that need NO GPU are marked [CPU]; the rest need the RTX 4080 (MACE on CUDA).
set -euo pipefail
cd "$(dirname "$0")/.."

stage="${1:-help}"

case "$stage" in
  # ---- simulation phases (GPU, MACE-OFF) ----------------------------------------
  phase0)  python scripts/phase0_sanity_check.py ;;                 # ~seconds
  phase1)  python scripts/phase1_geometry_opt.py ;;                 # ~seconds
  phase2)  python scripts/phase2_crystal_md.py ;;                   # ~minutes
  phase2p5) python scripts/phase2p5_npt_mtk.py ;;                   # ~minutes
  phase3)  python scripts/phase3a_build_melt.py && \
           python scripts/phase3a_equilibrate.py && \
           python scripts/phase3b_quench.py ;;                      # ~1-2 h
  phase3c) python scripts/phase3c_quench_ladder.py ;;               # ~11 h (overnight)
  phase3e) python scripts/phase3e_seed_scatter.py ;;               # ~13 h (8 seeds, overnight)
  phase4p5) python scripts/phase4p5_eos_permit.py && \
            python scripts/phase4p5_sorbitol_v0.py ;;               # < 1 GPU-day
  phase5-smoke) python scripts/phase5_smoke.py --seed 1001 --p-gpa 0.8 --t-hold 350 ;;
  phase5-probe) python scripts/phase5_probe.py --seed 1001 --p-gpa 0.8 --t-hold 350 ;;
  phase5-core)  bash scripts/run_phase5_core.sh ;;                  # ~1.5 GPU-days (cueq)

  # ---- analysis + derived products (mostly CPU) ---------------------------------
  validate)    python scripts/phase4_validate.py ;;                 # [CPU] 20 known-answer gates
  gates)       pytest -q ;;                                          # [CPU] same gates as pytest
  characterize) python scripts/phase4_characterize.py ;;           # [CPU] reads runs/*.traj
  figures)     python analysis/phase4_figures.py && \
               python analysis/phase45_p5_figures.py && \
               python analysis/fig_capability_frontier.py && \
               python analysis/fig_tg_seedscatter_fused.py && \
               python analysis/fig_eis_dose_response.py && \
               python analysis/fig_paired_differential.py ;;        # [CPU] regenerate figures
  results)     python analysis/regenerate_results.py ;;             # [CPU] RESULTS.md from JSON
  benchmark)   python analysis/make_benchmark_table.py ;;           # [CPU] docs/benchmark.md
  atlas)       python analysis/build_atlas.py ;;                    # [CPU] docs/index.html
  manifest)    python reproduce/make_manifest.py ;;                 # [CPU] provenance hashes
  video)       conda run -n ovito python analysis/make_melt_quench_video.py ;;  # [CPU] OVITO env

  # ---- convenience: everything that needs no GPU --------------------------------
  cpu-all)     bash "$0" gates && bash "$0" figures && bash "$0" results && \
               bash "$0" benchmark && bash "$0" atlas && bash "$0" manifest ;;

  help|*)
    echo "usage: bash reproduce/run_all.sh <stage>"
    echo "  GPU:  phase0 phase1 phase2 phase2p5 phase3 phase3c phase3e phase4p5"
    echo "        phase5-smoke phase5-probe phase5-core"
    echo "  CPU:  validate gates characterize figures results benchmark atlas manifest video"
    echo "  all-CPU: cpu-all"
    ;;
esac
