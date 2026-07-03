"""Molecular MOBILITY / relaxation observables for amorphous pharmaceutical solids.

This is the KINETIC side of Phase-4 characterization: how fast do molecules
actually move? In a glass-forming liquid near and below Tg, structural relaxation
slows by orders of magnitude while the *static* structure barely changes — so the
interesting physics of vitrification, and later of pressure-treatment (the thesis
question: does pressure accelerate structural relaxation?), lives in dynamics, not
in the RDF. Every observable here is computed on the **molecular centre of mass**
(sorbitol translates as a unit on the relevant time scale), using the LOCKED
time-unwrapped COM trajectory from ``trajutils.com_trajectory_unwrapped`` so that
periodic-boundary crossings do not fake or hide motion.

Observables implemented, and what each one tells you about a glass:

* ``msd``            — mean-squared displacement <|r(t)-r(0)|^2>. Slope in the
  long-time (diffusive) regime gives the self-diffusion coefficient; a *plateau*
  is the signature of caging (molecules rattling in the cage of their neighbours,
  the hallmark of an arrested/glassy state).
* ``diffusion_coefficient`` — D from the Einstein relation MSD = 6 D t, but ONLY
  if a genuine diffusive regime (log-log slope ~1) exists; otherwise it honestly
  refuses (arrested system).
* ``self_overlap`` — Q(t), fraction of molecules still near where they were a lag
  ago. A real-space, small-box-robust proxy for structural relaxation; decays
  from 1 to 0 as the liquid forgets its configuration.
* ``non_gaussian_alpha2`` — alpha2(t), the non-Gaussian parameter. Peaks at the
  time of maximal DYNAMICAL HETEROGENEITY — the coexistence of fast and slow
  regions that is the defining kinetic feature of supercooled liquids/glasses.
* ``fs_self`` — self intermediate scattering function F_s(q,t), the k-space
  correlation function whose alpha-relaxation time tau_alpha (via a KWW fit) is
  the standard quantitative measure of how sluggish the liquid is.
* ``kww_fit`` — stretched-exponential (Kohlrausch) fit A exp(-(t/tau)^beta);
  beta<1 quantifies the stretching that comes from dynamical heterogeneity.

Units are explicit everywhere: length Angstrom, time picoseconds (ps), the input
frame spacing is given in femtoseconds (``dt_fs``), D is returned in cm^2/s.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from mdtools import trajutils as tu


# ---------------------------------------------------------------------------
# internal: windowed (multiple-time-origin) displacement machinery
# ---------------------------------------------------------------------------
def _com_traj(frames, atoms_per_mol: int) -> np.ndarray:
    """Return the time-unwrapped COM trajectory ``(F, n_mol, 3)`` in Angstrom.

    Delegates to the LOCKED convention in ``trajutils`` so MSD/F_s/overlap all
    see identical, PBC-continuous coordinates.
    """
    coms, _cells = tu.com_trajectory_unwrapped(list(frames), atoms_per_mol)
    return np.asarray(coms, float)


def _max_lag(n_frames: int, max_lag_frac: float) -> int:
    """Largest lag (in frames) to evaluate, >=1, capped at ``max_lag_frac`` of run.

    We stop well short of the full length because large lags have very few
    independent time origins and are dominated by noise.
    """
    lag = int(np.floor(max_lag_frac * (n_frames - 1)))
    return max(1, min(lag, n_frames - 1))


def _windowed_displacements(coms: np.ndarray, lag: int) -> np.ndarray:
    """All COM displacement vectors at a given integer ``lag`` (frames).

    Uses every available time origin t0 (windowed / overlapping origins), which is
    the standard variance-reducing average for MSD-type observables in a stationary
    (equilibrated) trajectory. Returns shape ``(n_origins * n_mol, 3)``.
    """
    disp = coms[lag:] - coms[:-lag]          # (F-lag, n_mol, 3)
    return disp.reshape(-1, 3)


# ---------------------------------------------------------------------------
# mean-squared displacement + diffusion coefficient
# ---------------------------------------------------------------------------
def msd(frames, atoms_per_mol: int, dt_fs: float, max_lag_frac: float = 0.5) -> dict[str, Any]:
    """Mean-squared displacement of molecular COMs, multiple-time-origin averaged.

    Physics: MSD(t) = <|r_i(t0+t) - r_i(t0)|^2> averaged over molecules i and over
    all time origins t0. In a normal liquid it grows linearly (diffusion); in an
    arrested/glassy system it develops a plateau (caging) before, at most, a weak
    long-time rise. It is THE primary window on molecular mobility.

    Parameters
    ----------
    frames : iterable of ASE Atoms
        A time-ordered, ideally *equilibrated* trajectory.
    atoms_per_mol : int
        Block size for COM grouping (26 for sorbitol; pass 1 for per-atom MSD).
    dt_fs : float
        Real time between consecutive frames, in femtoseconds.
    max_lag_frac : float
        Evaluate lags up to this fraction of the trajectory length.

    Returns
    -------
    dict with ``lag_ps`` (n_lag,), ``msd_A2`` (n_lag,) in Angstrom^2, and
    ``n_origins`` (n_lag,) the number of time origins averaged at each lag.
    """
    coms = _com_traj(frames, atoms_per_mol)
    nfr = coms.shape[0]
    if nfr < 2:
        raise ValueError("need >=2 frames for MSD")
    lag_max = _max_lag(nfr, max_lag_frac)
    dt_ps = dt_fs * 1e-3

    lags = np.arange(1, lag_max + 1)
    msd_vals = np.empty(lag_max, float)
    n_orig = np.empty(lag_max, int)
    for k, lag in enumerate(lags):
        d = _windowed_displacements(coms, int(lag))
        msd_vals[k] = float(np.mean(np.sum(d * d, axis=1)))
        n_orig[k] = nfr - int(lag)
    return {"lag_ps": lags * dt_ps, "msd_A2": msd_vals, "n_origins": n_orig}


def diffusion_coefficient(msd_result: dict[str, Any]) -> dict[str, Any]:
    """Self-diffusion coefficient D from MSD, GATED on a real diffusive regime.

    Einstein relation in 3D: MSD(t) -> 6 D t at long times. The classic mistake is
    to fit a straight line through sub-diffusive (caged, slope<1) data and report a
    meaningless "D". We instead require a genuinely diffusive window: the local
    log-log slope d ln(MSD)/d ln(t) must sit in [0.85, 1.15] over a contiguous
    span of at least ~half a decade in time. If no such window exists (a glass, or
    a run too short to reach diffusion), we return ``D_cm2_s=None`` with a reason.

    Unit conversion: 1 Angstrom^2/ps = 1e-4 cm^2/s.

    FINITE-SIZE CAVEAT (not applied here): D measured under periodic boundary
    conditions in a finite box is systematically *too small* because the diffusing
    molecule drags a hydrodynamic backflow through its own periodic images. The
    Yeh-Hummer correction restores the infinite-system value,

        D_infinite = D_PBC + k_B * T * xi / (6 * pi * eta * L),   xi = 2.837297,

    where eta is the shear viscosity and L the cubic box edge. We do NOT apply it
    (eta is unknown here), so the D returned is a LOWER BOUND on the true D_inf.

    Parameters
    ----------
    msd_result : dict
        Output of :func:`msd` (needs ``lag_ps`` and ``msd_A2``).

    Returns
    -------
    dict with ``D_cm2_s`` (float or None), ``fit_range_ps`` ((t_lo, t_hi) or None),
    ``loglog_slope`` (best local slope seen, for diagnostics), and ``reason`` (str).
    """
    t = np.asarray(msd_result["lag_ps"], float)
    m = np.asarray(msd_result["msd_A2"], float)

    # need strictly positive t and MSD for a log-log analysis
    good = (t > 0) & (m > 0) & np.isfinite(t) & np.isfinite(m)
    t, m = t[good], m[good]
    if t.size < 4:
        return {"D_cm2_s": None, "fit_range_ps": None, "loglog_slope": float("nan"),
                "reason": "too few valid MSD points for a log-log slope"}

    lt, lm = np.log(t), np.log(m)
    # local slope via centred finite differences on the log-log curve
    slope = np.gradient(lm, lt)
    slope_max = float(np.nanmax(slope))

    in_band = (slope >= 0.85) & (slope <= 1.15)
    # require the contiguous diffusive window to span >= half a decade in time
    span_needed = np.log(10.0) * 0.5

    best = None  # (i0, i1, span)
    i = 0
    n = len(in_band)
    while i < n:
        if in_band[i]:
            j = i
            while j + 1 < n and in_band[j + 1]:
                j += 1
            span = lt[j] - lt[i]
            if span >= span_needed and (best is None or span > best[2]):
                best = (i, j, span)
            i = j + 1
        else:
            i += 1

    if best is None:
        return {"D_cm2_s": None, "fit_range_ps": None, "loglog_slope": slope_max,
                "reason": "no diffusive regime (sub-diffusive/arrested)"}

    i0, i1, _span = best
    # least-squares fit of MSD = 6 D t (through the origin) over the diffusive window
    tt, mm = t[i0:i1 + 1], m[i0:i1 + 1]
    slope_lin = float(np.dot(tt, mm) / np.dot(tt, tt))   # A^2/ps  = 6 D
    D_A2_ps = slope_lin / 6.0
    D_cm2_s = D_A2_ps * 1e-4
    return {"D_cm2_s": float(D_cm2_s), "fit_range_ps": (float(tt[0]), float(tt[-1])),
            "loglog_slope": float(np.mean(slope[i0:i1 + 1])),
            "reason": "diffusive regime found"}


# ---------------------------------------------------------------------------
# self-overlap order parameter Q(t)
# ---------------------------------------------------------------------------
def self_overlap(frames, atoms_per_mol: int, dt_fs: float, a: float = 1.0,
                 max_lag_frac: float = 0.5) -> dict[str, Any]:
    """Self-overlap order parameter Q(t): cage-escape / structural-relaxation proxy.

    Q(t) = < (1/N) sum_i theta(a - |r_i(t0+t) - r_i(t0)|) >, i.e. the fraction of
    molecules that are still within a distance ``a`` (Angstrom) of where they were
    a lag ``t`` ago, averaged over molecules and time origins. ``a`` is set to a
    fraction of a cage (~1 A, sub-nearest-neighbour) so that Q counts a molecule as
    "relaxed" once it has escaped its cage. Q decays from 1 (frozen) to ~0 (fully
    rearranged). It is more robust than F_s in small boxes because it needs no
    q-vector and is insensitive to the long-wavelength cutoff.

    Returns dict with ``lag_ps`` (n_lag,) and ``Q`` (n_lag,) in [0,1].
    """
    coms = _com_traj(frames, atoms_per_mol)
    nfr = coms.shape[0]
    if nfr < 2:
        raise ValueError("need >=2 frames for self-overlap")
    lag_max = _max_lag(nfr, max_lag_frac)
    dt_ps = dt_fs * 1e-3
    a2 = a * a

    lags = np.arange(1, lag_max + 1)
    Q = np.empty(lag_max, float)
    for k, lag in enumerate(lags):
        d = _windowed_displacements(coms, int(lag))
        r2 = np.sum(d * d, axis=1)
        Q[k] = float(np.mean(r2 <= a2))
    return {"lag_ps": lags * dt_ps, "Q": Q}


# ---------------------------------------------------------------------------
# non-Gaussian parameter alpha2(t)
# ---------------------------------------------------------------------------
def non_gaussian_alpha2(frames, atoms_per_mol: int, dt_fs: float,
                        max_lag_frac: float = 0.5) -> dict[str, Any]:
    """3D non-Gaussian parameter alpha2(t): dynamical-heterogeneity fingerprint.

    alpha2(t) = 3<dr^4> / (5<dr^2>^2) - 1, where dr is the COM displacement over
    lag t and the averages run over molecules and time origins. For purely
    Gaussian (Fickian) displacements alpha2 = 0; a POSITIVE peak means the
    displacement distribution has fat tails — a subpopulation of unusually mobile
    molecules coexisting with caged ones. The lag at the peak marks the time scale
    of maximal dynamical heterogeneity, a defining kinetic feature of supercooled
    liquids and glasses.

    Returns dict with ``lag_ps`` (n_lag,) and ``alpha2`` (n_lag,).
    """
    coms = _com_traj(frames, atoms_per_mol)
    nfr = coms.shape[0]
    if nfr < 2:
        raise ValueError("need >=2 frames for alpha2")
    lag_max = _max_lag(nfr, max_lag_frac)
    dt_ps = dt_fs * 1e-3

    lags = np.arange(1, lag_max + 1)
    a2 = np.empty(lag_max, float)
    for k, lag in enumerate(lags):
        d = _windowed_displacements(coms, int(lag))
        r2 = np.sum(d * d, axis=1)
        m2 = float(np.mean(r2))
        m4 = float(np.mean(r2 * r2))
        a2[k] = 3.0 * m4 / (5.0 * m2 * m2) - 1.0 if m2 > 0 else float("nan")
    return {"lag_ps": lags * dt_ps, "alpha2": a2}


# ---------------------------------------------------------------------------
# self intermediate scattering function F_s(q, t)
# ---------------------------------------------------------------------------
def fs_self(frames, atoms_per_mol: int, dt_fs: float, q: float | None = None,
            max_lag_frac: float = 0.5) -> dict[str, Any]:
    """Self intermediate scattering function F_s(q,t): the standard relaxation probe.

    F_s(q,t) = < cos(q . [r_i(t0+t) - r_i(t0)]) >, isotropically averaged over a
    set of q-vector directions at fixed magnitude ``q``, over molecules and time
    origins. Choosing q near the first peak of the static structure factor (~the
    inverse nearest-neighbour spacing) probes relaxation on the scale of one
    molecular diameter; F_s then decays from 1 as the liquid loses memory of that
    length scale. Its decay time is the alpha-relaxation time tau_alpha, the
    canonical measure of how sluggish a supercooled liquid is; fitting it with a
    stretched exponential (see :func:`kww_fit`) gives tau_alpha and the stretching
    exponent beta.

    IMPORTANT -- pass a MEASURED ``q``. Because this F_s is built on molecular
    CENTRES OF MASS, the matched wavevector is ``q* = 2*pi / d`` where ``d`` is the
    COM-COM first-neighbour distance (the first peak of the COM g(r)), NOT the
    atom-atom contact distance. For sorbitol that COM peak is ~6.1 A -> q* ~ 1.0
    A^-1 (the default here), not ~2.0 A^-1 (which would wrongly assume a ~3.1 A COM
    spacing -- that 3.1 A is the atom-atom H-bond distance, irrelevant to COMs).
    Always prefer to pass ``q`` from the run's own COM g(r) first peak; the default
    is only a fallback. Directions are averaged over the 13 symmetry-distinct unit
    directions of a cubic lattice (well-distributed on the sphere), plenty for an
    isotropic average in a small box.

    Returns dict with ``lag_ps`` (n_lag,), ``Fs`` (n_lag,) in [-.,1], and ``q``
    (the magnitude actually used, A^-1).
    """
    if q is None:
        q = 1.0  # A^-1 fallback, ~ 2*pi / 6.1 A (measured sorbitol COM first peak)

    coms = _com_traj(frames, atoms_per_mol)
    nfr = coms.shape[0]
    if nfr < 2:
        raise ValueError("need >=2 frames for F_s")
    lag_max = _max_lag(nfr, max_lag_frac)
    dt_ps = dt_fs * 1e-3

    # well-spread set of directions: the 13 distinct directions of a simple cubic
    # symmetry group (faces, edges, body diagonals) -> good isotropic average.
    dirs = np.array([
        [1, 0, 0], [0, 1, 0], [0, 0, 1],
        [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1],
        [1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1],
    ], float)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    qvecs = q * dirs                              # (nq, 3)

    lags = np.arange(1, lag_max + 1)
    Fs = np.empty(lag_max, float)
    for k, lag in enumerate(lags):
        d = _windowed_displacements(coms, int(lag))   # (M, 3)
        phase = d @ qvecs.T                            # (M, nq)
        Fs[k] = float(np.mean(np.cos(phase)))         # average over M and directions
    return {"lag_ps": lags * dt_ps, "Fs": Fs, "q": float(q)}


# ---------------------------------------------------------------------------
# stretched-exponential (KWW / Kohlrausch) fit
# ---------------------------------------------------------------------------
def kww_fit(t: Sequence[float], y: Sequence[float]) -> dict[str, Any]:
    """Fit A*exp(-(t/tau)^beta) (Kohlrausch-Williams-Watts) to a decaying series.

    Physics: the alpha-relaxation of a supercooled liquid is NOT a single
    exponential — it is *stretched*, y(t) = A exp(-(t/tau)^beta) with 0 < beta <= 1.
    tau is the relaxation time and beta<1 measures the non-exponentiality that
    arises from dynamical heterogeneity (a superposition of environments relaxing at
    different rates). Used to extract tau_alpha and beta from F_s(q,t) or Q(t).

    Guard rails: we only trust the fit if the data actually relax into the KWW
    regime — the series must fall below ~0.5 somewhere in the window. If it does
    not (a too-short run, or an arrested glass whose correlator never decays), or
    if the optimiser fails, we return ``ok=False`` with NaN parameters and the
    reason, rather than a spurious tau.

    Returns dict with ``A``, ``tau_ps``, ``beta``, ``ok`` (bool), and ``reason``.
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    m = np.isfinite(t) & np.isfinite(y)
    t, y = t[m], y[m]
    if t.size < 4:
        return {"A": float("nan"), "tau_ps": float("nan"), "beta": float("nan"),
                "ok": False, "reason": "too few points"}
    if np.nanmin(y) > 0.5:
        return {"A": float("nan"), "tau_ps": float("nan"), "beta": float("nan"),
                "ok": False, "reason": "does not decay below 0.5 within window"}

    from scipy.optimize import curve_fit

    def kww(tt, A, tau, beta):
        return A * np.exp(-(tt / tau) ** beta)

    # initial guess: A ~ y(0), tau ~ time to reach 1/e, beta ~ 0.7
    A0 = float(np.clip(y[0], 1e-6, 1.0))
    tgt = A0 / np.e
    below = np.where(y <= tgt)[0]
    tau0 = float(t[below[0]]) if below.size else float(t[len(t) // 2])
    tau0 = max(tau0, 1e-6)
    p0 = [A0, tau0, 0.7]
    lo = [0.0, 1e-6, 0.05]
    hi = [1.5, 10.0 * float(t[-1]) + 1.0, 1.0]
    try:
        popt, _ = curve_fit(kww, t, y, p0=p0, bounds=(lo, hi), maxfev=20000)
        A, tau, beta = (float(v) for v in popt)
        if not (np.isfinite(A) and np.isfinite(tau) and np.isfinite(beta)):
            raise RuntimeError("non-finite parameters")
        return {"A": A, "tau_ps": tau, "beta": beta, "ok": True, "reason": "ok"}
    except Exception as exc:  # noqa: BLE001
        return {"A": float("nan"), "tau_ps": float("nan"), "beta": float("nan"),
                "ok": False, "reason": f"curve_fit failed: {exc}"}


# ---------------------------------------------------------------------------
# optional plot helper (only file-writing function; explicit out_path)
# ---------------------------------------------------------------------------
def plot_msd(msd_result: dict[str, Any], out_path: str) -> str:
    """Log-log MSD vs lag with a reference slope-1 (diffusive) guide line.

    Purely a diagnostic convenience; the only side-effecting function in the
    module and it writes exactly to ``out_path``. Returns ``out_path``.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.asarray(msd_result["lag_ps"], float)
    m = np.asarray(msd_result["msd_A2"], float)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.loglog(t, m, "o-", ms=3, label="MSD")
    good = (t > 0) & (m > 0)
    if good.any():
        t0 = t[good][0]
        m0 = m[good][0]
        ax.loglog(t[good], m0 * (t[good] / t0), "k--", lw=1, label="slope 1 (diffusive)")
    ax.set_xlabel("lag (ps)")
    ax.set_ylabel(r"MSD ($\AA^2$)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
