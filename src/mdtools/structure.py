"""Static structural fingerprints that discriminate a glass/liquid from a crystal.

The central question of Phase 4 is: *is this thing actually amorphous?* All the
observables here answer that from a single (or time-averaged) snapshot, i.e. from
the instantaneous positions alone, no dynamics needed.

The physics:

* **Radial distribution function g(r).** The probability of finding a second
  particle a distance ``r`` away, relative to an ideal gas at the same density.
  An amorphous solid has a strong FIRST coordination shell (nearest neighbours are
  well defined by packing) but then g(r) decays to 1 with only weak, broad
  oscillations and **no sharp long-range peaks**. Sharp peaks persisting to large
  ``r`` are the signature of crystalline (translational) order. We compute it two
  ways: molecule-to-molecule via centres of mass (``rdf_com``, the cleanest packing
  fingerprint, free of intramolecular structure) and atom-to-atom (``rdf_all``,
  which additionally carries the intramolecular bond peaks).

* **Static structure factor S(q).** The reciprocal-space partner of g(r) (its
  Fourier transform). It is what a diffraction/scattering experiment measures, so
  it connects simulation to lab data. A crystal gives sharp Bragg peaks; a glass
  gives broad halos. WARNING for this project: the box is only ~15 A, so the
  smallest accessible wavevector is ``q_min = 2*pi/L ~ 0.42 A^-1``. The low-q
  region below that -- large-scale / compressibility structure ``S(q->0)``, not
  the FSDP (sorbitol's FSDP is higher, ~0.8-1.5 A^-1, and IS accessible) -- is a
  finite-size blind spot and must not be interpreted.

* **Steinhardt bond-orientational order q_l.** A rotation-invariant measure of the
  local angular arrangement of each particle's neighbours (via spherical harmonics
  of order ``l``). q6 is the classic crystallinity discriminator: FCC/HCP/BCC give
  characteristic, high, tightly-clustered q6 values (~0.575 for FCC), while a
  disordered packing gives lower q6 with a broad distribution. Here we compute it
  on molecular COMs so it reports on molecular packing order.

Units: distances Angstrom, wavevectors A^-1, everything dimensionless where noted.
All functions are pure (positions/params in, arrays/dicts out) except the optional
``plot_rdf`` helper which writes a figure to ``out_path``.
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from . import trajutils as tu


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _as_frame_list(frames) -> list:
    """Accept a single ASE ``Atoms`` or a list/generator; return a list of Atoms.

    Detects a single Atoms by the presence of ``get_positions`` (ase.Atoms has it;
    a list does not).
    """
    if hasattr(frames, "get_positions"):
        return [frames]
    return list(frames)


def _min_box_length(atoms) -> float:
    """Shortest cell edge length (Angstrom); sets minimum-image / q_min limits."""
    return float(np.min(atoms.cell.lengths()))


# --------------------------------------------------------------------------- #
# radial distribution functions
# --------------------------------------------------------------------------- #
def rdf_com(
    frames,
    atoms_per_mol: int,
    r_max: float | None = None,
    bins: int = 120,
) -> dict[str, Any]:
    """Molecular centre-of-mass radial distribution function g_COM(r).

    Physics: this is the cleanest amorphous fingerprint for a molecular solid. By
    collapsing every molecule to its COM we strip out intramolecular bond peaks and
    see only how molecules pack around each other. Expect a well-defined first
    coordination shell (a single broad peak) followed by decay to g -> 1, with NO
    sharp peaks at large r. Sharp, periodic far peaks would mean crystalline order.

    Averaged over all supplied frames (accepts a single ``Atoms`` or a
    list/generator of them). Uses each frame's own COMs and box (NPT-safe).

    ``r_max`` defaults to ``0.49 * min(box edge)`` to stay safely inside the
    minimum-image limit L/2 (beyond L/2 the histogram is corrupted by periodic
    self-images).

    Returns ``dict(r=(bins,) A, g=(bins,) dimensionless, r_max=float A)``.
    """
    import freud

    frame_list = _as_frame_list(frames)
    if not frame_list:
        raise ValueError("no frames supplied")

    if r_max is None:
        r_max = 0.49 * min(_min_box_length(a) for a in frame_list)

    rdf = freud.density.RDF(bins=bins, r_max=r_max)
    for atoms in frame_list:
        box = tu.ase_to_freud_box(atoms)
        coms = tu.molecular_com(atoms, atoms_per_mol, wrap=True)
        pts = box.wrap(coms)
        rdf.compute(system=(box, pts), reset=False)

    return {
        "r": np.asarray(rdf.bin_centers, float),
        "g": np.asarray(rdf.rdf, float),
        "r_max": float(r_max),
    }


def rdf_all(
    atoms,
    r_max: float | None = None,
    bins: int = 200,
) -> dict[str, Any]:
    """All-atom radial distribution function g(r) (includes intramolecular peaks).

    Physics: unlike the COM g(r), this contains the sharp intramolecular bond and
    angle peaks at short r (C-H ~1.1 A, C-C/C-O ~1.5 A, geminal ~2.5 A), then the
    intermolecular packing structure. Regression target for our sorbitol box: the
    curve should have risen to ~1 (no longer a deep exclusion hole) by ~3 A,
    matching a prior project check that the box is structurally big enough.

    Single frame in, ``dict(r=(bins,) A, g=(bins,))`` out. ``r_max`` defaults to
    ``0.49 * min(box edge)``.
    """
    import freud

    if r_max is None:
        r_max = 0.49 * _min_box_length(atoms)

    box = tu.ase_to_freud_box(atoms)
    pts = box.wrap(np.asarray(atoms.get_positions(), float))
    rdf = freud.density.RDF(bins=bins, r_max=r_max)
    rdf.compute(system=(box, pts))
    return {
        "r": np.asarray(rdf.bin_centers, float),
        "g": np.asarray(rdf.rdf, float),
        "r_max": float(r_max),
    }


# --------------------------------------------------------------------------- #
# static structure factor
# --------------------------------------------------------------------------- #
def structure_factor(
    frames,
    q_max: float = 8.0,
    bins: int = 120,
) -> dict[str, Any]:
    """Static structure factor S(q) on ALL atoms (freud Direct method).

    Physics: S(q) is the Fourier transform of g(r) and is exactly what a scattering
    experiment measures, so it links this simulation to lab diffraction. A glass
    shows broad amorphous halos; a crystal shows sharp Bragg spikes.

    FINITE-SIZE WARNING (important for this ~15 A box): the smallest wavevector a
    periodic box of edge L can represent is ``q_min = 2*pi/L`` (~0.42 A^-1 here).
    Below q_min there simply are no allowed k-points, so the low-q region is a
    genuine BLIND SPOT for this system size. What lives there is LARGE-SCALE /
    compressibility structure ``S(q->0)`` and any nanometre-scale heterogeneity --
    NOT the first-sharp-diffraction-peak: sorbitol's FSDP sits higher (~0.8-1.5
    A^-1) and IS accessible here. We compute q_min from the largest box edge (the
    most permissive), flag it, and mark only ``q >= q_min`` as trustworthy. To probe
    the S(q->0) / nanoscale region properly you need a much larger box.

    Averaged over all supplied frames. Returns
    ``dict(q, S, q_min, trust_mask, q_trust, S_trust)`` where ``trust_mask`` is a
    boolean over ``q`` (True = q>=q_min = physically accessible) and ``q_trust`` /
    ``S_trust`` are the masked, reportable arrays. All q in A^-1.
    """
    import freud

    frame_list = _as_frame_list(frames)
    if not frame_list:
        raise ValueError("no frames supplied")

    ssf = freud.diffraction.StaticStructureFactorDirect(bins=bins, k_max=q_max)
    for atoms in frame_list:
        box = tu.ase_to_freud_box(atoms)
        pts = box.wrap(np.asarray(atoms.get_positions(), float))
        ssf.compute(system=(box, pts), reset=False)

    q = np.asarray(ssf.bin_centers, float)
    S = np.asarray(ssf.S_k, float)

    # q_min from the LARGEST box edge across frames (most permissive lower bound).
    Lmax = max(float(np.max(a.cell.lengths())) for a in frame_list)
    q_min = 2.0 * np.pi / Lmax

    trust_mask = q >= q_min
    return {
        "q": q,
        "S": S,
        "q_min": float(q_min),
        "trust_mask": trust_mask,
        "q_trust": q[trust_mask],
        "S_trust": S[trust_mask],
    }


# --------------------------------------------------------------------------- #
# Steinhardt bond-orientational order
# --------------------------------------------------------------------------- #
def _steinhardt_points_box(points_or_atoms, atoms_per_mol: int | None):
    """Resolve the (points, box) pair for Steinhardt from either input form."""
    if hasattr(points_or_atoms, "get_positions"):
        atoms = points_or_atoms
        box = tu.ase_to_freud_box(atoms)
        if atoms_per_mol is not None:
            pts = tu.molecular_com(atoms, atoms_per_mol, wrap=True)
        else:
            pts = np.asarray(atoms.get_positions(), float)
        pts = box.wrap(pts)
        return pts, box
    # raw (points, box) tuple
    pts, box = points_or_atoms
    pts = np.asarray(pts, float)
    pts = box.wrap(pts)
    return pts, box


def steinhardt(
    points_or_atoms,
    l: int = 6,
    n_neighbors: int = 12,
    atoms_per_mol: int | None = None,
) -> dict[str, Any]:
    """Steinhardt bond-orientational order parameter q_l.

    Physics: q_l measures, for each particle, the rotation-invariant angular
    symmetry of the vectors to its ``n_neighbors`` nearest neighbours, expanded in
    order-``l`` spherical harmonics. A crystal produces a sharp, HIGH q6 with a very
    NARROW spread (all local environments are the same lattice geometry -- FCC ~0.575,
    BCC ~0.51, HCP ~0.485). A glass/liquid produces LOWER q6 with a BROAD
    distribution, because every molecule sees a slightly different disordered cage.
    q4 adds a second symmetry channel. Together they are the local crystal-vs-glass
    discriminator.

    Input: either an ASE ``Atoms`` (pass ``atoms_per_mol`` to compute on molecular
    COMs; omit it to compute on raw atoms) or a raw ``(points (N,3), freud box)``
    tuple. Uses the ``n_neighbors`` nearest neighbours (``exclude_ii``) so the
    result is density-independent.

    Returns for both q6 and q4:
    ``dict(l, ql_per_particle, ql_mean, ql_std, q6..., q4...)`` -- the requested
    ``l`` under the ``ql_*`` keys, plus explicit ``q6_*`` and ``q4_*`` keys.
    """
    import freud

    pts, box = _steinhardt_points_box(points_or_atoms, atoms_per_mol)
    system = (box, pts)
    query_args = dict(mode="nearest", num_neighbors=int(n_neighbors), exclude_ii=True)

    def _compute(order_l: int) -> np.ndarray:
        st = freud.order.Steinhardt(l=order_l)
        st.compute(system, neighbors=query_args)
        return np.asarray(st.particle_order, float)

    q6 = _compute(6)
    q4 = _compute(4)
    ql = _compute(l) if l not in (4, 6) else (q6 if l == 6 else q4)

    out: dict[str, Any] = {
        "l": int(l),
        "n_neighbors": int(n_neighbors),
        "ql_per_particle": ql,
        "ql_mean": float(np.mean(ql)),
        "ql_std": float(np.std(ql)),
        "q6_per_particle": q6,
        "q6_mean": float(np.mean(q6)),
        "q6_std": float(np.std(q6)),
        "q4_per_particle": q4,
        "q4_mean": float(np.mean(q4)),
        "q4_std": float(np.std(q4)),
    }
    return out


def classify_amorphous(
    atoms,
    atoms_per_mol: int,
    q6_ordered_min: float = 0.40,
    q6_std_max: float = 0.10,
) -> dict[str, Any]:
    """Boolean amorphous verdict from molecular-COM Steinhardt q6.

    Heuristic: a crystalline packing has a HIGH mean q6 (its local order is a
    well-defined lattice symmetry) AND a NARROW spread (all environments alike). A
    glass fails both -- lower mean and, crucially, a broad distribution. We call it
    amorphous unless BOTH ``q6_mean >= q6_ordered_min`` and ``q6_std <= q6_std_max``
    hold (i.e. it only counts as ordered when it is simultaneously high and tight).

    The default thresholds are deliberately conservative: reference FCC gives
    q6_mean ~0.575 with std ~0 (see the positive control in the tests), far above
    ``q6_ordered_min=0.40``; a molecular glass sits well below with a wide spread.

    Returns ``dict(amorphous, q6_mean, q6_std, q4_mean, q4_std, thresholds)``.
    """
    s = steinhardt(atoms, l=6, atoms_per_mol=atoms_per_mol)
    is_ordered = (s["q6_mean"] >= q6_ordered_min) and (s["q6_std"] <= q6_std_max)
    return {
        "amorphous": bool(not is_ordered),
        "q6_mean": s["q6_mean"],
        "q6_std": s["q6_std"],
        "q4_mean": s["q4_mean"],
        "q4_std": s["q4_std"],
        "thresholds": {"q6_ordered_min": q6_ordered_min, "q6_std_max": q6_std_max},
    }


# --------------------------------------------------------------------------- #
# optional plotting
# --------------------------------------------------------------------------- #
def plot_rdf(result: dict[str, Any], out_path: str) -> str:
    """Save a g(r) plot from an ``rdf_com``/``rdf_all`` result dict to ``out_path``.

    Draws the g=1 ideal-gas reference line so the decay-to-1 (amorphous) behaviour
    is obvious. Returns ``out_path``. This is the only side-effecting function.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = np.asarray(result["r"], float)
    g = np.asarray(result["g"], float)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(r, g, lw=1.5)
    ax.axhline(1.0, color="k", ls="--", lw=0.8, alpha=0.6)
    ax.set_xlabel(r"$r$ ($\AA$)")
    ax.set_ylabel(r"$g(r)$")
    ax.set_title("radial distribution function")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
