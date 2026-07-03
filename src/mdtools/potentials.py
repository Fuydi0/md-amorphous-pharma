"""MACE-OFF interatomic potential setup.

A *machine-learned interatomic potential* (MLIP) plays the same role a classical
force field would — given atomic positions it returns energy and forces — but it
is fit to quantum-chemistry (DFT) reference data, so it is far more accurate and
transferable, at a higher compute cost. MACE-OFF is an MLIP pretrained
specifically for organic molecules (H, C, N, O, F, P, S, Cl, Br, I), which is
exactly our domain (pharmaceutical solids).

In ASE, a potential is attached to an ``Atoms`` object as its ``calculator``:
the abstraction for "the thing that computes energy/forces for a configuration".
"""
from __future__ import annotations

from typing import Any, Literal


def make_mace_off_calc(
    model: Literal["small", "medium", "large"] = "medium",
    device: str = "cuda",
    default_dtype: str = "float32",
    enable_cueq: bool = False,
) -> Any:
    """Build a MACE-OFF ASE calculator.

    Parameters
    ----------
    model:
        MACE-OFF size. ``"medium"`` is the default accuracy/cost trade-off; drop
        to ``"small"`` if VRAM is tight, use ``"large"`` only for small systems
        that demand best accuracy.
    device:
        ``"cuda"`` (GPU) or ``"cpu"``. On this workstation use ``"cuda"``.
    default_dtype:
        ``"float32"`` is fast and memory-light and accurate enough with
        MACE-OFF medium. ``"float64"`` is heavier — only switch if you observe
        energy drift / poor conservation.
    enable_cueq:
        Turn on cuEquivariance-accelerated inference. Leave ``False`` until the
        baseline runs; enable once Phase 0 works (see CLAUDE.md gotchas).

    Notes
    -----
    ``enable_cueq`` is only forwarded when ``True`` so the default Phase 0 call
    never depends on that kwarg being present in the installed MACE version.
    """
    from mace.calculators import mace_off

    kwargs: dict[str, Any] = {
        "model": model,
        "device": device,
        "default_dtype": default_dtype,
    }
    if enable_cueq:
        kwargs["enable_cueq"] = True
    return mace_off(**kwargs)
