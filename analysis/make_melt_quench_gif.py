"""Render a small GIF of the sorbitol melt-quench for visualization.

Physics intent: give an intuitive *look* at the vitrification pipeline — the
liquid equilibrating at 500 K, then the quench to 150 K where molecular motion
freezes into the glass. This is a visual aid, NOT an analysis: nothing here is
measured, we just watch the system evolve.

Reads two existing trajectories (no MD, no MACE, no GPU, pure CPU):
  runs/phase3/sorbitol_melt_npt.traj   (melt / equilibration @ 500 K)
  runs/phase3c/sorbitol_quench_r20.traj (quench 500 -> 150 K, 20 K/ps, seed 1234)

Rendering choices:
  - molecules are wrapped WHOLE into the periodic cell (by molecular COM) so they
    are never split across a box face;
  - hydrogens are hidden (keep the C/O framework) for clarity and speed;
  - axis limits are fixed to the largest box so the cell breathing is visible;
  - each frame is titled with the stage, temperature (from velocities) and density.

Output: figures/animations/sorbitol_melt_quench.gif
"""
from __future__ import annotations

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ase.io.trajectory import Trajectory
from ase.visualize.plot import plot_atoms
from PIL import Image

ATOMS_PER_MOL = 26  # sorbitol C6H14O6
AMU_PER_A3_TO_G_CM3 = 1.66053906660  # amu/Å³ -> g/cm³
ROOT = "."
OUT = os.path.join("figures", "animations", "sorbitol_melt_quench.gif")
TMP = os.path.join(
    os.environ.get("TMPDIR", "/tmp"), "mq_frames"
)


def wrap_molecules(atoms, n_per_mol=ATOMS_PER_MOL):
    """Wrap each molecule into the primary cell as a rigid unit (COM-based).

    Plain atoms.wrap() shifts atoms independently and splits molecules that
    straddle a face; here we shift every atom of a molecule by the same integer
    number of cells needed to bring that molecule's COM into [0, 1) in fractional
    coordinates, keeping the molecule intact.
    """
    a = atoms.copy()
    scaled = a.get_scaled_positions(wrap=False)
    nmol = len(a) // n_per_mol
    for m in range(nmol):
        sl = slice(m * n_per_mol, (m + 1) * n_per_mol)
        shift = np.floor(scaled[sl].mean(axis=0))
        scaled[sl] -= shift
    a.set_scaled_positions(scaled)
    return a


def density_g_cm3(atoms):
    return atoms.get_masses().sum() / atoms.get_volume() * AMU_PER_A3_TO_G_CM3


def temperature_K(atoms):
    try:
        if atoms.get_momenta() is None or np.allclose(atoms.get_momenta(), 0):
            return None
        return atoms.get_temperature()
    except Exception:
        return None


def build_frame_list():
    """(atoms, stage_label) pairs: down-sampled melt then the full quench."""
    melt = Trajectory(os.path.join(ROOT, "runs/phase3/sorbitol_melt_npt.traj"))
    quench = Trajectory(os.path.join(ROOT, "runs/phase3c/sorbitol_quench_r20.traj"))
    frames = []
    for i in range(0, len(melt), 3):  # ~54 frames
        frames.append((melt[i], "Fusion / équilibrage"))
    for i in range(len(quench)):  # 36 frames
        frames.append((quench[i], "Trempe 500 → 150 K"))
    # hold on the final glass a moment
    for _ in range(6):
        frames.append((quench[len(quench) - 1], "Verre @ 150 K"))
    return frames


def main():
    os.makedirs(TMP, exist_ok=True)
    os.makedirs("figures/animations", exist_ok=True)
    frames = build_frame_list()

    lmax = max(float(np.max(a.cell.lengths())) for a, _ in frames)
    lim = (-0.12 * lmax, 1.12 * lmax)

    png_paths = []
    for k, (atoms, stage) in enumerate(frames):
        T = temperature_K(atoms)
        rho = density_g_cm3(atoms)

        disp = wrap_molecules(atoms)
        del disp[[at.index for at in disp if at.symbol == "H"]]  # hide H

        fig, ax = plt.subplots(figsize=(4.6, 4.6))
        plot_atoms(disp, ax, radii=0.7, rotation="-72x,12y,0z", show_unit_cell=2)
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal")
        ax.axis("off")
        tlabel = f"{T:.0f} K" if T is not None else "—"
        ax.set_title(
            f"Sorbitol (16 molécules) — melt-quench\n{stage}   |   "
            f"T = {tlabel}   ρ = {rho:.3f} g/cm³",
            fontsize=9,
        )
        p = os.path.join(TMP, f"f{k:04d}.png")
        fig.savefig(p, dpi=90, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        png_paths.append(p)

    imgs = [Image.open(p).convert("RGB") for p in png_paths]
    w, h = imgs[0].size
    imgs = [im.resize((w, h)) for im in imgs]  # guarantee identical sizes
    imgs[0].save(
        OUT,
        save_all=True,
        append_images=imgs[1:],
        duration=110,  # ms/frame ~9 fps
        loop=0,
        optimize=True,
    )
    print(f"wrote {OUT}  ({len(imgs)} frames, {os.path.getsize(OUT) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
