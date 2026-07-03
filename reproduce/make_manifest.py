"""Provenance manifest: SHA-256 of every committed result + the exact potential settings.

Records *what produced the numbers* so a reader can verify nothing silently drifted. Hashes
the JSON results (runs/**/*.json), the figures, and key config files; embeds the MACE-OFF
provenance (model, cutoff, dtype, acceleration, seeds) and stack versions. Trajectories
(.traj — gitignored, large) are listed by size only.

Deterministic on purpose (no timestamp): re-running on an unchanged tree yields an identical
MANIFEST.json, so a diff is meaningful.

Run: python reproduce/make_manifest.py  ->  reproduce/MANIFEST.json
"""
from __future__ import annotations

import glob
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROVENANCE = {
    "potential": "MACE-OFF medium",
    "cutoff_A": 5.0,
    "dtype": {"MD": "float32", "e_IS / EoS B0": "float64"},
    "acceleration": "cuEquivariance (cu13); float64 path exact vs non-cueq (1e-6 meV/atom), "
                    "float32 gap 0.15 meV/atom (benign)",
    "seeds": {"default": 1234, "seed_scatter_and_phase5": "1001-1008"},
    "stack": {"python": "3.11", "torch": "2.12.1+cu130", "mace-torch": "0.3.16", "ase": "3.29.0"},
    "hardware": "RTX 4080 SUPER 16 GB VRAM, Ryzen 9800X3D (8c), 32 GB RAM; WSL2 Ubuntu 24.04",
    "note": "Absolute densities carry MACE's ~1-7% over-densification (cutoff 5 A). All Phase-5 "
            "claims are paired same-seed differences in reduced strain, where this bias cancels.",
}

CONFIG_FILES = ["environment.yml", "CLAUDE.md", "PLAN_phases4-7.md",
                "docs/hypotheses.json", "docs/benchmark.md", "runs/phase5/PREREGISTRATION.md"]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p: str) -> str:
    return os.path.relpath(p, ROOT).replace(os.sep, "/")


def main():
    hashed = {}
    targets = sorted(glob.glob(os.path.join(ROOT, "runs", "**", "*.json"), recursive=True))
    targets += sorted(glob.glob(os.path.join(ROOT, "figures", "**", "*.png"), recursive=True))
    targets += [os.path.join(ROOT, c) for c in CONFIG_FILES]
    for p in targets:
        if os.path.exists(p):
            hashed[rel(p)] = {"sha256": sha256(p), "bytes": os.path.getsize(p)}

    trajs = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "runs", "**", "*.traj"), recursive=True)):
        trajs[rel(p)] = {"bytes": os.path.getsize(p)}

    manifest = {
        "provenance": PROVENANCE,
        "n_hashed_files": len(hashed),
        "n_trajectories": len(trajs),
        "files": hashed,
        "trajectories_by_size_only": trajs,
    }
    out = os.path.join(ROOT, "reproduce", "MANIFEST.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"wrote reproduce/MANIFEST.json  ({len(hashed)} files hashed, {len(trajs)} trajectories listed)")


if __name__ == "__main__":
    main()
