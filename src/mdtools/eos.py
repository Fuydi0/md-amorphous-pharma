"""Equation-of-state fitting for the P4.5 "pressure permit".

Pure, testable numerics for turning a cold (0 K) energy-volume curve into a bulk
modulus B0 and its pressure derivative B0', plus the adversarial gate diagnostics
the P4.5 design review demanded:

* fit BOTH 3rd-order Birch-Murnaghan and Vinet E(V) (they must agree, else the
  window/sampling is inadequate),
* return the FITTED B0' (do NOT trust an assumed value — the review showed a gate
  built on a guessed B0' cannot see the "two opposite-sign errors cancel at one
  pressure" trap),
* a SIGNED-RESIDUAL diagnostic: P_model(V) - P_reference(V) across the whole
  window. A residual that CROSSES ZERO mid-window is the fingerprint of a
  dispersion-vs-softening cancellation and must fail the gate even if the point B0
  looks fine.

Units: energies eV, volumes A^3, B0 internally eV/A^3, reported in GPa
(1 eV/A^3 = 160.21766208 GPa).
"""
from __future__ import annotations

from typing import Any

import numpy as np

EV_A3_TO_GPA = 160.21766208


# --------------------------------------------------------------------------- #
# energy-volume models (B0 in eV/A^3)
# --------------------------------------------------------------------------- #
def birch_murnaghan_energy(V, E0, V0, B0, B0p):
    """3rd-order Birch-Murnaghan E(V). B0 in eV/A^3."""
    V = np.asarray(V, float)
    eta = (V0 / V) ** (2.0 / 3.0)
    return E0 + (9.0 * V0 * B0 / 16.0) * (
        (eta - 1.0) ** 3 * B0p + (eta - 1.0) ** 2 * (6.0 - 4.0 * eta)
    )


def vinet_energy(V, E0, V0, B0, B0p):
    """Vinet (universal) E(V) — better for soft/compressible vdW solids."""
    V = np.asarray(V, float)
    x = (V / V0) ** (1.0 / 3.0)
    eta = 1.5 * (B0p - 1.0)
    return E0 + (4.0 * B0 * V0 / (B0p - 1.0) ** 2) * (
        1.0 - (1.0 - eta * (1.0 - x)) * np.exp(eta * (1.0 - x))
    )


def birch_murnaghan_pressure(V, V0, B0, B0p):
    """3rd-order Birch-Murnaghan P(V). B0 in eV/A^3 -> P in eV/A^3."""
    V = np.asarray(V, float)
    eta = (V0 / V) ** (2.0 / 3.0)
    return 1.5 * B0 * (eta ** 3.5 - eta ** 2.5) * (
        1.0 + 0.75 * (B0p - 4.0) * (eta - 1.0)
    )


# --------------------------------------------------------------------------- #
# fitting
# --------------------------------------------------------------------------- #
def fit_ev(volumes, energies, model: str = "birchmurnaghan") -> dict[str, Any]:
    """Fit an E(V) model, returning V0, E0, B0 (GPa) and the fitted B0'.

    ``model`` is ``"birchmurnaghan"`` or ``"vinet"``. Initial guesses come from a
    parabola through the minimum. Raises on too-few points.
    """
    from scipy.optimize import curve_fit

    V = np.asarray(volumes, float)
    E = np.asarray(energies, float)
    if V.size < 5:
        raise ValueError("need >= 5 (V, E) points for a stable 4-parameter EOS fit")

    # parabolic seed
    c2, c1, c0 = np.polyfit(V, E, 2)
    V0 = -c1 / (2.0 * c2)
    E0 = c0 + c1 * V0 + c2 * V0 ** 2
    B0 = 2.0 * c2 * V0            # eV/A^3, curvature at min
    p0 = [E0, V0, max(B0, 1e-3), 7.0]

    fn = birch_murnaghan_energy if model.startswith("birch") else vinet_energy
    lo = [-np.inf, V.min() * 0.8, 1e-4, 1.5]
    hi = [np.inf, V.max() * 1.2, 10.0, 15.0]
    popt, _ = curve_fit(fn, V, E, p0=p0, bounds=(lo, hi), maxfev=100000)
    E0f, V0f, B0f, B0pf = (float(x) for x in popt)
    resid = E - fn(V, *popt)
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    return {
        "model": model,
        "E0_eV": E0f,
        "V0_A3": V0f,
        "B0_GPa": B0f * EV_A3_TO_GPA,
        "B0_prime": B0pf,
        "rmse_eV": rmse,
    }


def pressure_from_stress_trace(stress_voigt_or_tensor) -> float:
    """Hydrostatic pressure (GPa) from an ASE stress (eV/A^3). P = -tr(sigma)/3."""
    s = np.asarray(stress_voigt_or_tensor, float)
    if s.shape == (3, 3):
        tr = np.trace(s)
    else:  # Voigt (6,)
        tr = s[0] + s[1] + s[2]
    return float(-tr / 3.0 * EV_A3_TO_GPA)


# --------------------------------------------------------------------------- #
# adversarial gate diagnostics
# --------------------------------------------------------------------------- #
def signed_residual_diagnostic(volumes, pressures_GPa, V0, B0_ref_GPa,
                               B0p_ref: float = 7.0) -> dict[str, Any]:
    """Compare measured P(V) to a REFERENCE Birch-Murnaghan curve and look for the
    opposite-sign cancellation fingerprint.

    Returns the signed residual r(V) = P_measured - P_reference across the window,
    its max abs value, and whether it CROSSES ZERO in the interior (excluding the
    trivial crossing at V0 where both pressures vanish). An interior sign change of
    the residual means the model over-stiffens at one compression and under-stiffens
    at another — two errors of opposite sign that a single-point B0 match would
    hide. ``crosses_zero=True`` should FAIL the gate.
    """
    V = np.asarray(volumes, float)
    P = np.asarray(pressures_GPa, float)
    B0_ref = B0_ref_GPa / EV_A3_TO_GPA
    P_ref = birch_murnaghan_pressure(V, V0, B0_ref, B0p_ref) * EV_A3_TO_GPA
    resid = P - P_ref

    # Both P and P_ref vanish at V0, so the residual ALWAYS flips sign across V0 for
    # any B0 mismatch -- that trivial crossing is not the cancellation signature. The
    # real fingerprint is a sign change WITHIN a single branch (compression OR
    # expansion): over-stiff at one compression and under-stiff at another. So test
    # each branch separately, excluding the near-V0 points.
    # A crossing only counts if BOTH the + and - excursions within the branch are
    # SIGNIFICANT (not sub-0.1-GPa relaxation/fit noise wiggling across zero near a
    # good fit). Threshold scales with the residual but has an absolute floor.
    thr = max(0.10, 0.25 * float(np.max(np.abs(resid))))

    def branch_flips(mask):
        r = resid[mask]
        return bool(np.any(r > thr) and np.any(r < -thr))

    comp = V < V0 * (1.0 - 0.005)
    expn = V > V0 * (1.0 + 0.005)
    crosses = branch_flips(comp) or branch_flips(expn)
    return {
        "residual_GPa": resid.tolist(),
        "max_abs_residual_GPa": float(np.max(np.abs(resid))),
        "crosses_zero_interior": crosses,
        "compression_branch_flips": branch_flips(comp),
        "expansion_branch_flips": branch_flips(expn),
        "B0p_ref_used": B0p_ref,
    }
