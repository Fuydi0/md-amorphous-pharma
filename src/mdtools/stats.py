"""Honest error bars for correlated MD data, and the paired-difference machinery
the Phase 4+ plan is built on.

Two problems this module solves:

1. **Correlated samples.** Successive MD frames are NOT independent, so the naive
   standard error ``std/sqrt(N)`` UNDERESTIMATES the true uncertainty (often by a
   large factor). ``block_average`` (Flyvbjerg & Petersen, JCP 1989) repeatedly
   coarse-grains the series into blocks; the block-SEM rises and then plateaus
   once blocks exceed the correlation time. The plateau is the correct SEM.
   ``integrated_autocorr_time`` gives the same information as a number of frames.

2. **Beating the seed noise.** This project measured a brutal per-quench noise
   floor (single-seed Tg +/-95 K, glass density ~4.6% scatter). The plan's answer
   is a PAIRED design: branch the SAME glass into reference vs treated and report
   the per-seed difference. ``paired_difference`` does the paired-t statistics and
   ``n_pairs_for_effect`` the power analysis (how many seeds to resolve a target
   effect above the paired noise).
"""
from __future__ import annotations

from typing import Any

import numpy as np


def block_average(x, min_blocks: int = 4) -> dict[str, Any]:
    """Flyvbjerg-Petersen block averaging of a 1-D time series.

    Returns a dict with the mean, the naive (uncorrelated) SEM, the plateau SEM
    (the honest one), the ratio of the two (~sqrt of the correlation length), and
    the full SEM-vs-block-size curve so the plateau can be eyeballed/plotted.

    ``min_blocks`` stops the halving before the block count drops too low for a
    meaningful variance estimate.
    """
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n0 = len(x)
    if n0 < 2 * min_blocks:
        m = float(x.mean()) if n0 else float("nan")
        s = float(x.std(ddof=1) / np.sqrt(n0)) if n0 > 1 else float("nan")
        return {"mean": m, "sem_naive": s, "sem": s, "sem_ratio": 1.0,
                "n": n0, "curve": [(n0, s)]}

    mean = float(x.mean())
    sem_naive = float(x.std(ddof=1) / np.sqrt(n0))

    curve = []
    y = x.copy()
    while len(y) >= 2 * min_blocks:
        n = len(y)
        sem = float(y.std(ddof=1) / np.sqrt(n))
        curve.append((n, sem))
        # pairwise-average adjacent points (drop the last if odd)
        if len(y) % 2:
            y = y[:-1]
        y = 0.5 * (y[0::2] + y[1::2])

    sems = np.array([s for _, s in curve])
    # plateau estimate = max over the coarser half (correlated series -> SEM rises to plateau)
    half = max(1, len(sems) // 2)
    sem_plateau = float(np.max(sems[-half:]))
    return {"mean": mean, "sem_naive": sem_naive, "sem": sem_plateau,
            "sem_ratio": (sem_plateau / sem_naive if sem_naive > 0 else float("nan")),
            "n": n0, "curve": curve}


def integrated_autocorr_time(x, c: float = 5.0) -> float:
    """Integrated autocorrelation time tau_int (in frames), self-consistent window.

    ``tau_int = 1 + 2*sum_{t>=1} rho(t)``, truncated at the first ``M`` with
    ``M >= c*tau_int`` (Sokal's automatic windowing) to avoid summing noise. The
    number of effectively independent samples is ``N / (2*tau_int)`` roughly.
    """
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 4:
        return 1.0
    x = x - x.mean()
    var = float(np.dot(x, x) / n)
    if var == 0:
        return 1.0
    # autocovariance via FFT
    f = np.fft.rfft(x, n=2 * n)
    acf = np.fft.irfft(f * np.conjugate(f))[:n].real
    acf /= acf[0]
    tau = 1.0
    for m in range(1, n):
        tau += 2.0 * acf[m]
        if m >= c * tau:
            break
    return float(max(tau, 1.0))


def paired_difference(treated, reference) -> dict[str, Any]:
    """Paired-difference statistics for per-seed (treated - reference) results.

    Pass two equal-length sequences aligned by seed. Returns the mean paired
    delta, its SEM, a paired t-test (t, two-sided p, dof), the effect size
    (Cohen's d_z), and |delta|/sem as the practical signal-to-noise. ``None``
    entries are dropped pairwise.
    """
    t = np.asarray(treated, float)
    r = np.asarray(reference, float)
    if t.shape != r.shape:
        raise ValueError("treated and reference must be the same length")
    d = t - r
    d = d[np.isfinite(d)]
    n = len(d)
    out: dict[str, Any] = {"n_pairs": n, "mean_delta": float(d.mean()) if n else float("nan")}
    if n < 2:
        out.update({"sem": float("nan"), "t": float("nan"), "p_value": float("nan"),
                    "dz": float("nan"), "snr": float("nan"), "std_delta": float("nan")})
        return out
    sd = float(d.std(ddof=1))
    sem = sd / np.sqrt(n)
    out["std_delta"] = sd
    out["sem"] = float(sem)
    out["dz"] = float(d.mean() / sd) if sd > 0 else float("inf")
    out["snr"] = float(abs(d.mean()) / sem) if sem > 0 else float("inf")
    try:
        from scipy import stats

        tt = stats.ttest_rel(t[np.isfinite(t - r)], r[np.isfinite(t - r)])
        out["t"] = float(tt.statistic)
        out["p_value"] = float(tt.pvalue)
        out["dof"] = n - 1
    except Exception:  # noqa: BLE001
        out["t"] = float(d.mean() / sem)
        out["p_value"] = float("nan")
        out["dof"] = n - 1
    return out


def n_pairs_for_effect(sigma_delta: float, effect: float, power: float = 0.80,
                       alpha: float = 0.05) -> int:
    """Seeds (pairs) needed to resolve a paired effect at given power/alpha.

    Normal-approximation power formula ``n = ((z_{a/2}+z_b) * sigma_delta / effect)^2``
    with a small-sample +2 pad for the t-vs-z correction. ``sigma_delta`` is the
    per-pair SD of the difference, ``effect`` the target mean difference (same
    units). Returns an integer >= 2.
    """
    from math import ceil

    try:
        from scipy.stats import norm

        za = norm.ppf(1.0 - alpha / 2.0)
        zb = norm.ppf(power)
    except Exception:  # noqa: BLE001
        za, zb = 1.959963985, 0.8416212336  # alpha=0.05, power=0.80
    if effect == 0:
        return 10 ** 6
    n = ((za + zb) * sigma_delta / abs(effect)) ** 2
    return max(2, int(ceil(n)) + 2)
