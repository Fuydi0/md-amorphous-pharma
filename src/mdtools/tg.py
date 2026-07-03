"""Glass-transition temperature: locate Tg on a quench, and extrapolate its
cooling-rate dependence toward experimental rates.

Two things live here.

1. ``estimate_tg`` -- the per-run estimator (shared with Phase 3b). Tg is located
   as the intersection of a *liquid-branch* and a *glass-branch* straight line fit
   to an observable (potential energy or density) vs temperature. Above Tg the
   liquid expands/relaxes freely (one slope); below Tg the structure is frozen
   (a different, smaller slope). The kink between them is the glass transition.

2. ``fit_tg_vs_rate`` / ``analyze_tg_rate`` -- the Phase 3c analysis. **Why we need
   it:** MD must quench ~1e14x faster than a calorimeter (K/ps vs K/min), and a
   faster quench freezes the liquid "too early", at a HIGHER apparent Tg. So a raw
   simulated Tg is systematically inflated. Quenching the *same* equilibrated
   liquid at several rates ``q`` and fitting ``Tg(q)`` lets us (a) measure the
   rate-sensitivity ``dTg/dlog10(q)`` (a fragility-related quantity) and (b)
   extrapolate toward the experimental rate. Two models:

   * **Linear-in-log:** ``Tg = c + d*log10(q)``. Robust; the slope ``d`` (K per
     decade) is the headline number. Because the true ``Tg(q)`` curve *flattens*
     as ``q`` decreases, a straight line extrapolated over ~14 decades
     **undershoots** -- so its extrapolated value is a *lower bound* on Tg.

   * **VFT-saturation:** ``Tg(q) = T0 + B / (lnK - ln q)``. Derived by setting the
     structural relaxation time at the transition equal to the available time,
     ``tau(Tg) ~ 1/q``, with a Vogel-Fulcher-Tammann law
     ``tau(T) = tau0 * exp(B/(T - T0))``. As ``q -> 0`` the denominator grows and
     ``Tg -> T0`` (the Vogel temperature): the curve flattens, which is the
     physically correct behaviour. Evaluated at the finite experimental rate it
     gives the principled estimate. (The experimental Tg is NOT T0 -- it sits a
     finite amount above it, reached at a finite, very slow rate.)

   With only 4-6 points the extrapolation is genuinely uncertain; report BOTH
   models -- truth is bracketed between them -- and always quote the per-rate Tg
   and the slope, which are the solid results.

The VFT fit is done with **numpy only** (no scipy): at a fixed ``T0`` the model
linearises -- ``1/(Tg - T0)`` is linear in ``ln q`` -- so we scan ``T0`` on a 1-D
grid with an inner linear fit and keep the ``T0`` minimising the residual.
"""
from __future__ import annotations

import math
from typing import Any


def estimate_tg(
    temps,
    values,
    min_points: int = 8,
    t_bounds: tuple[float, float] | None = None,
    min_slope_contrast: float = 0.0,
):
    """Locate a glass transition as the intersection of two linear branches.

    Scans every interior split point, fits a line to the high-T side and a line to
    the low-T side, and returns ``(Tg, low_fit, high_fit)`` for the best *valid*
    split, where ``*_fit`` are numpy ``polyfit`` coefficient pairs
    ``[slope, intercept]``.

    Robustness guards (important on small systems, where the kink is weak and the
    two-line intersection is numerically unstable -- two near-parallel branches
    intersect at an absurd temperature, e.g. 972 K):

    * ``t_bounds=(t_min, t_max)`` rejects any split whose intersection falls
      outside the quench window -- a Tg above the melt or below the end point is
      meaningless.
    * ``min_slope_contrast`` requires a real change of slope:
      ``|s_hi - s_lo| / (|s_hi| + |s_lo|) >= min_slope_contrast``. A near-linear
      curve (no detectable Cp / expansivity step) is reported as *undetectable*
      rather than fitted to noise.

    Among valid splits the one minimising the total squared residual wins.
    Returns ``(None, None, None)`` if there are fewer than ``min_points`` points or
    if no split satisfies the guards (Tg undetectable at this rate/size).

    ``values`` is potential energy per atom or density. With defaults
    (``t_bounds=None``, ``min_slope_contrast=0``) the behaviour matches the
    original unconstrained estimator.
    """
    import numpy as np

    T = np.asarray(temps, float)
    y = np.asarray(values, float)
    order = np.argsort(T)
    T, y = T[order], y[order]
    if len(T) < min_points:
        return None, None, None

    best = None
    for i in range(3, len(T) - 3):
        lo = np.polyfit(T[: i + 1], y[: i + 1], 1)
        hi = np.polyfit(T[i:], y[i:], 1)
        if abs(lo[0] - hi[0]) < 1e-12:
            continue
        tg = (hi[1] - lo[1]) / (lo[0] - hi[0])
        if t_bounds is not None and not (t_bounds[0] <= tg <= t_bounds[1]):
            continue
        contrast = abs(hi[0] - lo[0]) / (abs(hi[0]) + abs(lo[0]) + 1e-300)
        if contrast < min_slope_contrast:
            continue
        res = np.sum((np.polyval(lo, T[: i + 1]) - y[: i + 1]) ** 2)
        res += np.sum((np.polyval(hi, T[i:]) - y[i:]) ** 2)
        if best is None or res < best[0]:
            best = (res, lo, hi, tg)
    if best is None:
        return None, None, None
    return float(best[3]), best[1], best[2]


def rate_K_per_ps_from_K_per_min(rate_K_per_min: float) -> float:
    """Convert a calorimetric rate (K/min) to K/ps. 10 K/min -> ~1.67e-13 K/ps."""
    return rate_K_per_min / 60.0 * 1.0e-12


def fit_tg_linear_log(rates, tgs) -> dict[str, float]:
    """Fit ``Tg = c + d*log10(q)``. Returns ``c`` (intercept), ``d`` (K/decade), R^2."""
    import numpy as np

    x = np.log10(np.asarray(rates, float))
    y = np.asarray(tgs, float)
    d, c = np.polyfit(x, y, 1)  # y = d*x + c
    resid = y - (d * x + c)
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"intercept_K": float(c), "slope_K_per_decade": float(d), "r2": r2}


def predict_tg_linear(fit: dict[str, float], rate_K_per_ps: float) -> float:
    """Tg predicted by the linear-in-log fit at a given cooling rate."""
    return fit["intercept_K"] + fit["slope_K_per_decade"] * math.log10(rate_K_per_ps)


def fit_tg_vft(rates, tgs, n_grid: int = 600, t0_span_K: float = 250.0):
    """Fit the VFT-saturation model ``Tg(q) = T0 + B/(lnK - ln q)`` (numpy only).

    1-D grid search over the Vogel temperature ``T0`` (which must lie below the
    lowest measured Tg); at each ``T0`` the model is linear in ``ln q`` for the
    transformed variable ``u = 1/(Tg - T0)``, fit by least squares. Keeps the
    ``T0`` minimising the RMSE reconstructed in Tg-space.

    Returns ``dict(T0_K, B_K, lnK, rmse_K)`` or ``None`` if it cannot fit (need >=3
    points, and a physical branch with B>0).
    """
    import numpy as np

    q = np.asarray(rates, float)
    y = np.asarray(tgs, float)
    if len(q) < 3:
        return None
    lnq = np.log(q)
    y_min = float(y.min())

    t0_hi = y_min - 1.0
    t0_lo = max(1.0, y_min - t0_span_K)
    if t0_hi <= t0_lo:
        return None

    best = None
    for T0 in np.linspace(t0_lo, t0_hi, n_grid):
        u = 1.0 / (y - T0)  # all > 0 since T0 < y_min <= y
        bc, a = np.polyfit(lnq, u, 1)  # u = bc*ln q + a
        if bc >= 0:  # unphysical: relaxation time must grow as q (and T) drop
            continue
        denom = a + bc * lnq
        if np.any(denom <= 0):
            continue
        pred = T0 + 1.0 / denom
        rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
        if best is None or rmse < best[0]:
            best = (rmse, float(T0), float(a), float(bc))

    if best is None:
        return None
    rmse, T0, a, bc = best
    # u = (lnK/B) - (1/B) ln q  ==>  bc = -1/B, a = lnK/B
    B = -1.0 / bc
    lnK = a * B
    return {"T0_K": T0, "B_K": B, "lnK": lnK, "rmse_K": rmse}


def predict_tg_vft(fit: dict[str, float], rate_K_per_ps: float):
    """Tg predicted by the VFT-saturation fit at a given rate; ``None`` if the model
    is invalid there (denominator non-positive -- rate too high for this fit)."""
    denom = fit["lnK"] - math.log(rate_K_per_ps)
    if denom <= 0:
        return None
    return fit["T0_K"] + fit["B_K"] / denom


def analyze_tg_rate(
    rates,
    tgs,
    rate_exp_K_per_ps: float,
    tg_exp_K: float | None = None,
) -> dict[str, Any]:
    """Fit both models to ``(rates, tgs)`` and extrapolate to ``rate_exp_K_per_ps``.

    Returns a JSON-serializable summary: the two fits, the extrapolated Tg from
    each (which bracket the answer: linear = lower bound, VFT = principled), and
    the residual vs an experimental Tg if provided. ``rates``/``tgs`` must be
    cleaned of ``None`` by the caller.
    """
    lin = fit_tg_linear_log(rates, tgs)
    vft = fit_tg_vft(rates, tgs)

    tg_lin = predict_tg_linear(lin, rate_exp_K_per_ps)
    tg_vft = predict_tg_vft(vft, rate_exp_K_per_ps) if vft else None

    out: dict[str, Any] = {
        "n_rates": len(list(rates)),
        "rate_exp_K_per_ps": rate_exp_K_per_ps,
        "linear_fit": lin,
        "vft_fit": vft,
        "tg_extrap_linear_K": float(tg_lin),
        "tg_extrap_vft_K": (float(tg_vft) if tg_vft is not None else None),
    }
    if tg_exp_K is not None:
        out["tg_exp_K"] = float(tg_exp_K)
        out["resid_linear_K"] = float(tg_lin - tg_exp_K)
        out["resid_vft_K"] = (
            float(tg_vft - tg_exp_K) if tg_vft is not None else None
        )
    return out


def plot_tg_vs_rate(
    rates,
    tg_energy,
    tg_density,
    analysis_energy: dict[str, Any] | None,
    analysis_density: dict[str, Any] | None,
    rate_exp_K_per_ps: float,
    tg_exp_K: float | None,
    out_path,
    title: str = "Tg vs cooling rate",
):
    """Draw the headline figure: Tg vs log10(cooling rate), with the linear and
    VFT fits extended across ~15 decades to the experimental rate.

    Energy-based Tg is the primary series (filled circles); density-based Tg is
    shown for comparison (open squares). Returns the saved path. matplotlib is
    imported lazily so importing this module never requires it.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rates = np.asarray(list(rates), float)
    x_data = np.log10(rates)
    x_exp = math.log10(rate_exp_K_per_ps)
    q_line = np.logspace(x_exp, math.log10(rates.max()) + 0.4, 240)
    xl = np.log10(q_line)

    fig, ax = plt.subplots(figsize=(8.2, 5.2))

    def _draw(tgs, analysis, color, marker, fill, label):
        tgs = np.asarray([np.nan if t is None else t for t in tgs], float)
        good = ~np.isnan(tgs)
        ax.scatter(
            x_data[good], tgs[good],
            facecolors=(color if fill else "none"), edgecolors=color,
            marker=marker, s=55, zorder=5, label=f"{label} (MD)",
        )
        if not analysis:
            return
        lin = analysis.get("linear_fit")
        if lin:
            yl = lin["intercept_K"] + lin["slope_K_per_decade"] * xl
            ax.plot(xl, yl, "--", color=color, lw=1.0, alpha=0.9,
                    label=f"{label}: linear ({lin['slope_K_per_decade']:.1f} K/dec)")
        vft = analysis.get("vft_fit")
        if vft:
            denom = vft["lnK"] - np.log(q_line)
            yv = np.where(denom > 0, vft["T0_K"] + vft["B_K"] / denom, np.nan)
            ax.plot(xl, yv, "-", color=color, lw=1.6,
                    label=f"{label}: VFT (T0={vft['T0_K']:.0f} K)")
        te = analysis.get("tg_extrap_vft_K")
        tl = analysis.get("tg_extrap_linear_K")
        if te is not None:
            ax.scatter([x_exp], [te], color=color, marker="*", s=160, zorder=6)
        if tl is not None:
            ax.scatter([x_exp], [tl], facecolors="none", edgecolors=color,
                       marker="*", s=160, zorder=6)

    _draw(tg_energy, analysis_energy, "#1f77b4", "o", True, "energy-Tg")
    _draw(tg_density, analysis_density, "#ff7f0e", "s", False, "density-Tg")

    # Clamp the y-axis: the LINEAR extrapolation plunges (often below 0 K over ~14
    # decades -- that is the point, it is unphysical and must saturate), so we fix
    # sensible limits from the data / VFT asymptote / experimental Tg and let the
    # linear line simply clip out the bottom.
    finite = [t for t in list(tg_energy) + list(tg_density) if t is not None]
    lo_cands = list(finite)
    hi_cands = list(finite)
    for ana in (analysis_energy, analysis_density):
        if ana and ana.get("vft_fit"):
            lo_cands.append(ana["vft_fit"]["T0_K"])
        if ana and ana.get("tg_extrap_vft_K") is not None:
            lo_cands.append(ana["tg_extrap_vft_K"])
    if tg_exp_K is not None:
        lo_cands.append(tg_exp_K)
        hi_cands.append(tg_exp_K)
    if not lo_cands:  # nothing located (e.g. <8 T points): fall back to a sane range
        lo_cands, hi_cands = [200.0], [400.0]
    y_lo = max(0.0, min(lo_cands) - 25.0)
    y_hi = max(hi_cands) + 25.0
    ax.set_ylim(y_lo, y_hi)

    ax.axvline(x_exp, ls=":", color="grey", lw=1.0)
    ax.annotate("experimental\nrate (~10 K/min)", (x_exp, y_hi),
                xytext=(x_exp + 0.4, y_hi), va="top", fontsize=8, color="grey")
    if tg_exp_K is not None:
        ax.axhline(tg_exp_K, ls="-.", color="green", lw=1.0)
        ax.annotate(f"expt Tg = {tg_exp_K:.0f} K", (xl.min(), tg_exp_K),
                    xytext=(xl.min() + 0.3, tg_exp_K + 4), color="green", fontsize=9)

    ax.set_xlabel(r"$\log_{10}$ cooling rate  (K/ps)")
    ax.set_ylabel("Tg (K)")
    ax.set_title(title)
    ax.legend(fontsize=7.5, loc="best", framealpha=0.9)
    ax.grid(True, alpha=0.25)

    from pathlib import Path

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path
