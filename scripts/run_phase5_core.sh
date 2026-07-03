#!/bin/bash
# Detached launcher for the Phase 5 core run (Step A: 0.8 GPa x 4 pairs).
# Idempotent + resumable: re-running this after a shutdown resumes automatically
# (finished seeds are skipped, an interrupted pair continues from its last checkpoint).
#
# Launch (survives terminal close):
#   tmux new-session -d -s p5core 'bash scripts/run_phase5_core.sh'
# Watch:     tmux attach -t p5core     (detach: Ctrl-b then d)   OR   tail -f runs/phase5/core.log
# Resume after a shutdown: just run the same tmux command again.
set -u
source ~/miniforge3/etc/profile.d/conda.sh
conda activate md
cd "/mnt/c/Users/timoc/Documents/MD of Amorphous Pharmaceutical Solids"
echo "=== phase5_core launch $(date -u +%Y-%m-%dT%H:%M:%SZ) ===" >> runs/phase5/core.log
python scripts/phase5_core.py 2>&1 | tee -a runs/phase5/core.log
echo "CORE_FINISHED exit=${PIPESTATUS[0]} $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a runs/phase5/core.log
