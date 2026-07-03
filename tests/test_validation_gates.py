"""Known-answer validation gates as a pytest suite (CI-runnable, CPU only, no MACE/GPU).

Promotes the analysis instruments' known-answer checks from ``scripts/phase4_validate.py``
into standard pytest tests — the runnable proof that the analysis code is correct *before*
any number is trusted (the project's doctrine: no conclusion until the gates are green).

Two groups:
  * ANALYTIC — synthetic inputs only (no data files, no MACE): a free-particle random walk
    with known D, an AR(1) series with a known autocorrelation, a KWW curve with known
    (tau, beta), a perfect FCC crystal (q6=0.575), etc. These are the credibility floor and
    run anywhere the ``md`` env is installed (even a clean CI checkout).
  * DATA — additionally read the committed ``runs/`` snapshots (crystal/glass/liquid) and
    SKIP automatically if those inputs are absent.

Run (md env, repo root):  pytest -q
"""
import importlib.util
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

# load the existing gate definitions as a module (reuse, do not duplicate)
_spec = importlib.util.spec_from_file_location(
    "phase4_validate", os.path.join(ROOT, "scripts", "phase4_validate.py"))
p4v = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p4v)

ANALYTIC = [
    p4v.gate_com_mic,
    p4v.gate_com_unwrap,
    p4v.gate_msd_free_particle,
    p4v.gate_steinhardt_fcc,
    p4v.gate_block_average,
    p4v.gate_autocorr_time,
    p4v.gate_paired_difference,
    p4v.gate_power_analysis,
    p4v.gate_kww_recovery,
]

DATA = [
    (p4v.gate_msd_crystal_arrested, [p4v.CRYSTAL_TRAJ]),
    (p4v.gate_msd_growth_vs_arrest, [p4v.LIQUID_TRAJ, p4v.CRYSTAL_TRAJ]),
    (p4v.gate_steinhardt_glass, [p4v.GLASS_SNAP]),
    (p4v.gate_rdf_regression, [p4v.GLASS_SNAP]),
    (p4v.gate_sq_finite_size_guard, [p4v.GLASS_SNAP]),
    (p4v.gate_voronoi_tiling, [p4v.GLASS_SNAP]),
    (p4v.gate_probe_cavities, [p4v.GLASS_SNAP]),
    (p4v.gate_hbond_topology, [p4v.GLASS_SNAP]),
    (p4v.gate_hbond_lifetime_runs, [p4v.LIQUID_TRAJ]),
    (p4v.gate_delta_cp_anchor, p4v.QUENCH_CSVS),
]


@pytest.mark.parametrize("gate", ANALYTIC, ids=[g.__name__ for g in ANALYTIC])
def test_analytic_gate(gate):
    """The instrument must land on its known analytic answer (raises AssertionError if not)."""
    detail, _values = gate()
    assert detail


@pytest.mark.parametrize("gate,paths", DATA, ids=[g.__name__ for g, _ in DATA])
def test_data_gate(gate, paths):
    """Known-answer check that reads a committed snapshot; skipped if it is absent."""
    missing = [str(p) for p in paths if not os.path.exists(p)]
    if missing:
        pytest.skip("données absentes: " + ", ".join(os.path.basename(m) for m in missing))
    detail, _values = gate()
    assert detail
