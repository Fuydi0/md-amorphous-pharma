"""Hydrogen-bond network analysis for amorphous polyol solids (sorbitol glass).

Why this matters physically
---------------------------
Sorbitol (C6H14O6) is a hexitol: six hydroxyl (O-H) groups per molecule and no
other polar chemistry. Essentially all of its cohesion, its high glass-forming
ability, and its slow structural relaxation come from a dense, disordered
**hydrogen-bond network** linking those hydroxyls. In the glass this network is
what "freezes"; the whole thesis question -- how pressure accelerates structural
relaxation -- is, at the molecular level, the question of how pressure REWIRES
this network (compressing it, changing coordination, shortening lifetimes).

So the observables here are the ones that characterise an H-bonded glass:

* **How many H-bonds per molecule** (network connectivity / coordination). For a
  glassy polyol most donors and acceptors are satisfied, so we expect roughly
  3-6 H-bonds per molecule. A hotter liquid disrupts a few (thermal breaking),
  and pressure should push the count up.
* **H-bond lifetime** tau (dynamics). The intermittent time-correlation
  C(t) = <h(0)h(t)>/<h> measures how long a given donor-acceptor pair stays (or
  keeps re-forming) bonded. In a glass tau is long; a faster-relaxing (e.g.
  pressure-treated) system should show a shorter tau.

Geometric H-bond definition (the standard one)
----------------------------------------------
A hydrogen bond ``O_d-H ... O_a`` exists when:

  1. ``H ... O_a`` distance <= ``d_max`` (default 2.5 Angstrom -- the usual
     donor-H to acceptor cutoff for O-H...O), and
  2. the angle ``O_d-H...O_a`` >= ``angle_min`` (default 130 deg; a straight bond
     is 180 deg, and O-H...O bonds are close to linear).

The donor's own oxygen is always excluded (an O-H cannot H-bond to its own O).
Intramolecular H-bonds (donor and acceptor on the SAME molecule) can be included
or excluded; for network/relaxation questions the INTERmolecular ones matter, so
they are excluded by default.

All distances and angles use the minimum-image convention with the frame's cell,
so a bond across a periodic face is counted correctly (NPT box fluctuation is
tolerated because each frame carries its own cell).

Units: distances in Angstrom, angles in degrees, times in ps, lifetime tau in ps.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

# --------------------------------------------------------------------------- #
# Minimum-image helpers (pure numpy, MIC-aware via the fractional round trick) #
# --------------------------------------------------------------------------- #


def _mic_vectors(a: np.ndarray, b: np.ndarray, cell: np.ndarray, inv: np.ndarray) -> np.ndarray:
    """Minimum-image displacement vectors ``a - b`` (broadcast), in Angstrom.

    ``a`` and ``b`` broadcast to a common ``(..., 3)`` shape. We fold the raw
    displacement into fractional coordinates, round to the nearest image, and map
    back to Cartesian -- correct for a general (triclinic) cell.
    """
    d = a - b
    f = d @ inv
    f -= np.round(f)
    return f @ cell


# --------------------------------------------------------------------------- #
# Donor / acceptor topology                                                   #
# --------------------------------------------------------------------------- #


def find_donors_acceptors(atoms, oh_cutoff: float = 1.2) -> dict:
    """Identify hydroxyl donor O-H pairs and acceptor oxygens from geometry.

    We do NOT rely on a bond list. Donors are found geometrically: any H whose
    minimum-image distance to an O is <= ``oh_cutoff`` (default 1.2 Angstrom; a
    covalent O-H is ~0.97 Angstrom, so 1.2 cleanly separates covalent O-H from
    the ~1.8-2.5 Angstrom H...O of a hydrogen bond). Every O atom is a potential
    acceptor (a hydroxyl O has a lone pair regardless of whether it also donates).

    For sorbitol this yields exactly 6 donor O-H per molecule (96 total for the
    16-molecule box) and 6 acceptor O per molecule (96 total) -- the six
    hydroxyls. The remaining 8 H per molecule are C-H (never within 1.2 Angstrom
    of an O) and are correctly rejected.

    Parameters
    ----------
    atoms : ase.Atoms
        A single frame; ``atoms.cell`` and ``pbc`` are used for MIC.
    oh_cutoff : float
        Covalent O-H cutoff in Angstrom.

    Returns
    -------
    dict with keys
        ``donor_OH`` : list[(O_idx, H_idx)] covalent hydroxyl pairs.
        ``acceptor_O`` : list[int] all oxygen indices.
        ``h_to_donor_O`` : dict[H_idx -> O_idx] the parent O of each donor H.
    """
    sym = np.asarray(atoms.get_chemical_symbols())
    pos = np.asarray(atoms.get_positions(), float)
    cell = np.asarray(atoms.cell, float)
    inv = np.linalg.inv(cell)

    O = np.where(sym == "O")[0]
    H = np.where(sym == "H")[0]

    donor_OH: list[tuple[int, int]] = []
    h_to_donor_O: dict[int, int] = {}

    if len(O) and len(H):
        # (nH, nO, 3) minimum-image displacements H -> O
        dvec = _mic_vectors(pos[H][:, None, :], pos[O][None, :, :], cell, inv)
        dist = np.linalg.norm(dvec, axis=2)  # (nH, nO)
        for hi, h in enumerate(H):
            o_local = np.where(dist[hi] <= oh_cutoff)[0]
            if len(o_local):
                # nearest O is the covalently bonded parent
                o = int(O[o_local[np.argmin(dist[hi, o_local])]])
                donor_OH.append((o, int(h)))
                h_to_donor_O[int(h)] = o

    return {
        "donor_OH": donor_OH,
        "acceptor_O": [int(o) for o in O],
        "h_to_donor_O": h_to_donor_O,
    }


# --------------------------------------------------------------------------- #
# Per-frame H-bond counting                                                    #
# --------------------------------------------------------------------------- #


def count_hbonds(
    atoms,
    atoms_per_mol: int,
    d_max: float = 2.5,
    angle_min: float = 130.0,
    include_intramolecular: bool = False,
    oh_cutoff: float = 1.2,
) -> dict:
    """Count geometric hydrogen bonds in a single frame.

    A bond ``O_d-H ... O_a`` is counted when ``|H...O_a| <= d_max`` (Angstrom)
    AND the angle ``O_d-H...O_a >= angle_min`` (deg). The donor's own oxygen is
    always excluded; same-molecule donor/acceptor pairs are excluded unless
    ``include_intramolecular=True``.

    Molecule membership uses the contiguous layout (molecule ``k`` = atoms
    ``[k*atoms_per_mol : (k+1)*atoms_per_mol]``), consistent with the rest of the
    toolbox.

    Returns
    -------
    dict with keys
        ``n_hbonds`` : int, total H-bonds in the frame.
        ``per_molecule_mean`` : float, ``n_hbonds / n_mol`` (network coordination;
            note a single bond couples two molecules, so this counts bonds
            *involving* a molecule as a donor -- summed over donors / n_mol).
        ``hbonds`` : list of dicts, one per bond, with
            ``donor_O``, ``H``, ``acceptor_O`` indices, ``dist`` (H...O_a,
            Angstrom) and ``angle`` (O_d-H...O_a, deg).
    """
    sym = np.asarray(atoms.get_chemical_symbols())
    pos = np.asarray(atoms.get_positions(), float)
    cell = np.asarray(atoms.cell, float)
    inv = np.linalg.inv(cell)
    n_mol = len(atoms) // atoms_per_mol

    da = find_donors_acceptors(atoms, oh_cutoff=oh_cutoff)
    donor_OH = da["donor_OH"]
    acc = np.asarray(da["acceptor_O"], dtype=int)

    hbonds: list[dict] = []
    if not donor_OH or len(acc) == 0:
        return {"n_hbonds": 0, "per_molecule_mean": 0.0, "hbonds": hbonds}

    angle_cos_min = np.cos(np.deg2rad(angle_min))

    for o_d, h in donor_OH:
        mol_d = o_d // atoms_per_mol
        # H -> acceptor O displacement (MIC), for all acceptors at once
        dvec_HA = _mic_vectors(pos[acc], pos[h], cell, inv)  # (nAcc,3) = O_a - H
        dist_HA = np.linalg.norm(dvec_HA, axis=1)

        # H -> donor O displacement (MIC), single vector
        dvec_HD = _mic_vectors(pos[o_d], pos[h], cell, inv)  # O_d - H
        # angle O_d-H...O_a is between (O_d - H) and (O_a - H)
        norm_HD = np.linalg.norm(dvec_HD)

        for ai, o_a in enumerate(acc):
            if o_a == o_d:
                continue  # never bond to own oxygen
            if not include_intramolecular and (o_a // atoms_per_mol) == mol_d:
                continue
            r = dist_HA[ai]
            if r > d_max or r < 1e-6:
                continue
            cos_ang = float(np.dot(dvec_HD, dvec_HA[ai]) / (norm_HD * r))
            cos_ang = max(-1.0, min(1.0, cos_ang))
            # cos is monotonically DECREASING in angle, so the angle >= angle_min
            # criterion is equivalent to cos_ang <= cos(angle_min).
            if cos_ang <= angle_cos_min:
                angle = float(np.rad2deg(np.arccos(cos_ang)))
                hbonds.append(
                    {
                        "donor_O": int(o_d),
                        "H": int(h),
                        "acceptor_O": int(o_a),
                        "dist": float(r),
                        "angle": angle,
                    }
                )

    n = len(hbonds)
    return {
        "n_hbonds": n,
        "per_molecule_mean": (n / n_mol) if n_mol else 0.0,
        "hbonds": hbonds,
    }


def _hbond_pair_set(atoms, atoms_per_mol, d_max, angle_min, include_intramolecular, oh_cutoff):
    """Return the frame's H-bonds as a ``set{(H_idx, acceptor_O_idx)}``.

    A donor H plus an acceptor O uniquely identifies a specific bond (the donor O
    is fixed by the H), which is exactly the object whose persistence in time the
    lifetime correlation tracks.
    """
    res = count_hbonds(
        atoms,
        atoms_per_mol,
        d_max=d_max,
        angle_min=angle_min,
        include_intramolecular=include_intramolecular,
        oh_cutoff=oh_cutoff,
    )
    return {(b["H"], b["acceptor_O"]) for b in res["hbonds"]}


# --------------------------------------------------------------------------- #
# H-bond lifetime (time-correlation)                                           #
# --------------------------------------------------------------------------- #


def hbond_lifetime(
    frames: Iterable,
    atoms_per_mol: int,
    dt_fs: float,
    d_max: float = 2.5,
    angle_min: float = 130.0,
    intermittent: bool = True,
    include_intramolecular: bool = False,
    oh_cutoff: float = 1.2,
) -> dict:
    """H-bond time-correlation function and lifetime tau (ps).

    We define, for each donor-acceptor pair ``p = (H, O_a)``, a binary occupancy
    ``h_p(t) = 1`` if that pair is H-bonded in frame ``t`` else 0. The
    (unnormalised) correlation is

        C(t) = < h_p(0) h_p(t) >_p,t0  /  < h_p(0) >_p,t0

    averaged over all pairs and all time origins, then normalised so ``C(0)=1``.

    * **Intermittent** definition (default, Luzar-Chandler): ``h_p(t)`` is
      evaluated independently at each time and a bond may break and RE-FORM. This
      correlation decays on the structural-relaxation timescale of the network
      and is the physically relevant "how long does a connection persist" measure
      for a glass.
    * **Continuous** definition (``intermittent=False``): the pair must stay bonded
      at EVERY intervening frame; the first break ends the count. This decays
      faster (it measures uninterrupted bond duration).

    tau is reported two ways: ``tau_ps`` from a single-exponential fit
    ``C(t)=exp(-t/tau)`` (via scipy if available, least-squares on log C over the
    reliably-positive part), and ``tau_1e_ps`` the first lag where C(t) crosses
    1/e (linearly interpolated). For a glass the fit tends to overestimate because
    the decay is stretched, so both are returned.

    Parameters
    ----------
    frames : iterable of ase.Atoms
        Time-ordered frames at uniform spacing ``dt_fs``.
    dt_fs : float
        Frame spacing in femtoseconds (e.g. 25.0 for loginterval-50 x 0.5 fs).

    Returns
    -------
    dict with keys
        ``tau_ps`` : float, exponential-fit lifetime (ps); NaN if fit fails.
        ``tau_1e_ps`` : float, 1/e crossing lag (ps); NaN if C never reaches 1/e.
        ``C_t`` : (nlag,) normalised correlation, ``C_t[0]==1``.
        ``lag_ps`` : (nlag,) lag times in ps.
        ``mean_h`` : float, mean occupancy <h> (fraction of ever-seen pairs that
            are bonded at a random time).
        ``n_pairs_tracked`` : int, number of distinct pairs seen at any origin.
    """
    frame_list = list(frames)
    F = len(frame_list)
    dt_ps = dt_fs / 1000.0
    if F < 2:
        raise ValueError("need >= 2 frames for a lifetime correlation")

    # Per-frame H-bond pair sets.
    sets = [
        _hbond_pair_set(fr, atoms_per_mol, d_max, angle_min, include_intramolecular, oh_cutoff)
        for fr in frame_list
    ]

    # Universe of pairs ever seen -> stable integer indexing -> boolean occupancy
    # matrix h[t, p].
    all_pairs = sorted(set().union(*sets)) if any(sets) else []
    if not all_pairs:
        raise ValueError("no H-bonds found in any frame; check cutoffs / topology")
    pidx = {p: i for i, p in enumerate(all_pairs)}
    P = len(all_pairs)
    h = np.zeros((F, P), dtype=bool)
    for t, s in enumerate(sets):
        for p in s:
            h[t, pidx[p]] = True

    mean_h = float(h.mean())

    nlag = F  # lags 0 .. F-1
    C = np.zeros(nlag, dtype=float)
    # numerator <h(0)h(t)> and normaliser <h(0)> averaged over origins.
    for lag in range(nlag):
        t0_max = F - lag
        if intermittent:
            prod = h[:t0_max] & h[lag : lag + t0_max]  # (t0_max, P)
            num = prod.sum()
            den = h[:t0_max].sum()  # <h(0)> over the same origins
        else:
            # continuous: bond must survive every frame in [t0, t0+lag]
            if lag == 0:
                prod = h[:t0_max]
            else:
                # cumulative AND along the window
                surv = h[:t0_max].copy()
                for k in range(1, lag + 1):
                    surv &= h[k : k + t0_max]
                prod = surv
            num = prod.sum()
            den = h[:t0_max].sum()
        C[lag] = (num / den) if den > 0 else 0.0

    # Normalise so C(0) = 1 (den==num at lag 0 already gives 1, but guard).
    if C[0] > 0:
        C = C / C[0]
    lag_ps = np.arange(nlag) * dt_ps

    tau_1e_ps = _crossing_1e(lag_ps, C)
    tau_ps = _fit_exponential_tau(lag_ps, C)

    return {
        "tau_ps": tau_ps,
        "tau_1e_ps": tau_1e_ps,
        "C_t": C,
        "lag_ps": lag_ps,
        "mean_h": mean_h,
        "n_pairs_tracked": P,
    }


def _crossing_1e(lag_ps: np.ndarray, C: np.ndarray) -> float:
    """First lag where C drops to 1/e, linearly interpolated; NaN if never."""
    thr = 1.0 / np.e
    below = np.where(C <= thr)[0]
    if len(below) == 0:
        return float("nan")
    i = below[0]
    if i == 0:
        return 0.0
    c0, c1 = C[i - 1], C[i]
    if c0 == c1:
        return float(lag_ps[i])
    frac = (c0 - thr) / (c0 - c1)
    return float(lag_ps[i - 1] + frac * (lag_ps[i] - lag_ps[i - 1]))


def _fit_exponential_tau(lag_ps: np.ndarray, C: np.ndarray) -> float:
    """Single-exponential fit C=exp(-t/tau); tau in ps. NaN on failure.

    Uses scipy.optimize.curve_fit when available; else a log-linear least squares
    on the positive portion. Only the part of the curve with C>0.02 is used so the
    noisy tail does not dominate.
    """
    mask = C > 0.02
    if mask.sum() < 2:
        return float("nan")
    t = lag_ps[mask]
    c = C[mask]
    try:
        from scipy.optimize import curve_fit

        def model(tt, tau):
            return np.exp(-tt / tau)

        guess = _crossing_1e(lag_ps, C)
        if not np.isfinite(guess) or guess <= 0:
            guess = float(t[-1]) if t[-1] > 0 else 1.0
        popt, _ = curve_fit(model, t, c, p0=[guess], maxfev=10000, bounds=(1e-6, np.inf))
        return float(popt[0])
    except Exception:
        # log-linear fallback: ln C = -t/tau
        pos = c > 0
        if pos.sum() < 2:
            return float("nan")
        slope = np.polyfit(t[pos], np.log(c[pos]), 1)[0]
        if slope >= 0:
            return float("nan")
        return float(-1.0 / slope)


# --------------------------------------------------------------------------- #
# Optional plot helper (only side-effecting function; takes an out_path)       #
# --------------------------------------------------------------------------- #


def plot_hbond_correlation(result: dict, out_path: str, title: str | None = None) -> str:
    """Plot C(t) from :func:`hbond_lifetime` to ``out_path``. Returns the path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(result["lag_ps"], result["C_t"], "-o", ms=3, lw=1.2)
    ax.axhline(1.0 / np.e, ls="--", c="k", lw=0.8, label="1/e")
    ax.set_xlabel("lag time (ps)")
    ax.set_ylabel("C(t)  (intermittent H-bond correlation)")
    ax.set_ylim(0, 1.02)
    ax.legend()
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path
