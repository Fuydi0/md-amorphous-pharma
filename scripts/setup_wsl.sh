#!/usr/bin/env bash
# setup_wsl.sh - Phase 0 environment bootstrap for the MD amorphous-solids lab.
#
# Run INSIDE WSL2 Ubuntu (NOT on a /mnt/c path). Idempotent: safe to re-run.
# Installs everything into the WSL2 Linux filesystem and needs NO sudo:
#   - Miniforge (conda + mamba) into ~/miniforge3
#   - conda env "md" (Python 3.11)
#   - PyTorch with the CUDA 13.0 wheel (cu130) - current stable (torch 2.12.x),
#     matches the Windows driver 591.86 (CUDA 13.1 capable)
#   - mace-torch + ase
# then runs a quick GPU + MACE-OFF smoke test.
#
# Install commands verified against official sources on 2026-06-29
# (PyTorch 2.12 dropped cu128/cu129; cu130 is the current stable CUDA wheel).

set -euo pipefail

MINIFORGE_DIR="$HOME/miniforge3"
ENV_NAME="md"
PY_VERSION="3.11"
TORCH_INDEX="https://download.pytorch.org/whl/cu130"   # CUDA 13.0 wheels

echo "==> [0/5] Checking GPU passthrough (nvidia-smi) ..."
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
elif [ -x /usr/lib/wsl/lib/nvidia-smi ]; then
  /usr/lib/wsl/lib/nvidia-smi || true
else
  echo "!! nvidia-smi not found in WSL2 - GPU passthrough is not working."
  echo "   Fix on the Windows side: update the NVIDIA driver, then in PowerShell run"
  echo "   'wsl --update' and 'wsl --shutdown', reopen Ubuntu, and re-run this script."
  exit 1
fi

echo "==> [1/5] Installing Miniforge (conda/mamba) into $MINIFORGE_DIR ..."
if [ ! -d "$MINIFORGE_DIR" ]; then
  installer="$HOME/Miniforge3-$(uname)-$(uname -m).sh"
  curl -fsSL -o "$installer" \
    "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
  bash "$installer" -b -p "$MINIFORGE_DIR"
  rm -f "$installer"
  "$MINIFORGE_DIR/bin/conda" init bash
  "$MINIFORGE_DIR/bin/conda" config --set auto_activate_base false
else
  echo "    Miniforge already present, skipping."
fi

# Make conda usable in THIS non-interactive shell (conda init only affects new shells).
# shellcheck disable=SC1091
source "$MINIFORGE_DIR/etc/profile.d/conda.sh"

echo "==> [2/5] Creating conda env '$ENV_NAME' (Python $PY_VERSION) ..."
if ! conda env list | grep -qE "^${ENV_NAME}[[:space:]]"; then
  conda create -y -n "$ENV_NAME" "python=$PY_VERSION"
else
  echo "    Env '$ENV_NAME' already exists, skipping."
fi
conda activate "$ENV_NAME"
echo "    Active: $(python --version)  ($(which python))"

echo "==> [3/5] Installing PyTorch (CUDA 13.0 / cu130) ..."
python -m pip install --upgrade pip
python -m pip install torch --index-url "$TORCH_INDEX"

echo "    Verifying CUDA is visible to PyTorch ..."
python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda runtime", torch.version.cuda,
      "| cuda available", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA not available to PyTorch - see README troubleshooting."
print("GPU:", torch.cuda.get_device_name(0))
PY

echo "==> [4/5] Installing MACE (mace-torch) + ASE ..."
python -m pip install --upgrade mace-torch ase

echo "==> [5/5] Smoke test: MACE-OFF medium energy of H2O on the GPU ..."
python - <<'PY'
from mace.calculators import mace_off
from ase import build
atoms = build.molecule("H2O")
atoms.calc = mace_off(model="medium", device="cuda", default_dtype="float32")
print("H2O potential energy:", atoms.get_potential_energy(), "eV")
PY

echo ""
echo "============================================================"
echo " Phase 0 environment ready.  conda env: $ENV_NAME"
echo " Activate later with:  conda activate $ENV_NAME"
echo " Full sanity check:    python scripts/phase0_sanity_check.py"
echo "============================================================"
