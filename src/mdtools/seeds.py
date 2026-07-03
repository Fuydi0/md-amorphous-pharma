"""Reproducibility: fix the RNG seeds a run depends on.

MD is chaotic — trajectories diverge exponentially from tiny perturbations — so
we cannot expect bitwise-identical *dynamics* across machines. What we *can*
control is the stochastic input we choose: initial velocities (drawn from a
Maxwell-Boltzmann distribution) and any thermostat noise. Fixing the seed makes
those reproducible, which is what reproducibility means in practice here.
"""
from __future__ import annotations


def set_global_seed(seed: int = 1234) -> int:
    """Seed Python, NumPy and (if present) PyTorch CPU+CUDA RNGs. Returns ``seed``."""
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed
