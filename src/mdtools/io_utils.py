"""Small I/O helpers for saving run configuration alongside outputs.

Reproducibility rule (CLAUDE.md): every run writes its full parameter set
(model, device, dtype, seed, and later T, P, timestep, steps, ...) next to its
outputs, so any result can be traced back to exactly how it was produced.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def save_run_config(path: str | Path, config: dict[str, Any]) -> Path:
    """Write ``config`` as pretty JSON, creating parent dirs as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    return path
