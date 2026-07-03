"""Configurable high-quality video (MP4/GIF) of the sorbitol melt-quench, via OVITO.

Supersedes make_melt_quench_gif_ovito.py: same OVITO ray-traced look, but every knob
is a command-line option (camera, cell thickness, hydrogens, resolution, orbit,
renderer, format...). See analysis/VIDEO_OPTIONS.md for the full option reference
and example commands.

Runs headless in the isolated `ovito` conda env (pure CPU, no MACE/GPU):
    conda run -n ovito python analysis/make_melt_quench_video.py [options]

Pipeline: ASE reads the two existing trajectories -> wraps molecules whole ->
extended-XYZ -> OVITO (bonds, element colours, cell) ray-traces each frame to PNG
(resumable) -> Pillow overlays a title -> ffmpeg encodes MP4 and/or Pillow makes a GIF.
An optional "turntable" segment orbits the final glass so you see it from all sides.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from ase.io import write
from ase.io.trajectory import Trajectory

ATOMS_PER_MOL = 26  # sorbitol C6H14O6
AMU_A3_TO_G_CM3 = 1.66053906660
WORK = "/tmp/mq_ovito"

VIEWS = {  # camera viewing direction (camera looks ALONG -dir toward the scene)
    "iso": (-1.3, -2.0, -1.1),
    "corner": (-1.0, -1.0, -1.0),
    "front": (0.0, -1.0, 0.0),
    "side": (-1.0, 0.0, 0.0),
    "top": (0.0, 0.0, -1.0),
}
ELEM = {  # symbol -> (rgb, radius Å)
    "H": ((0.90, 0.90, 0.92), 0.23),
    "C": ((0.34, 0.34, 0.38), 0.40),
    "O": ((0.85, 0.17, 0.15), 0.42),
    "N": ((0.20, 0.35, 0.90), 0.42),
}


# ---------------- geometry helpers ----------------
def wrap_molecules(atoms, n=ATOMS_PER_MOL):
    """Make each molecule contiguous (un-split across box faces), then bring its
    centroid into the primary cell. The input frames are per-atom wrapped by the MD
    engine, so molecules straddling a face are split; we first unwrap each molecule
    by minimum image relative to its first atom (no stray atoms), then shift it whole.
    """
    a = atoms.copy()
    cell = np.array(a.cell)
    inv = np.linalg.inv(cell)
    pos = a.get_positions()
    for m in range(len(a) // n):
        sl = slice(m * n, (m + 1) * n)
        block = pos[sl]
        d = (block - block[0]) @ inv
        d -= np.round(d)                     # minimum image -> contiguous molecule
        block = block[0] + d @ cell
        block -= np.floor(block.mean(0) @ inv) @ cell  # centroid into the cell
        pos[sl] = block
    a.set_positions(pos)
    return a


def density(atoms):
    return atoms.get_masses().sum() / atoms.get_volume() * AMU_A3_TO_G_CM3


def temperature(atoms):
    try:
        p = atoms.get_momenta()
        return None if p is None or np.allclose(p, 0) else atoms.get_temperature()
    except Exception:
        return None


def rot_z(vec, deg):
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    x, y, z = vec
    return (x * c - y * s, x * s + y * c, z)


def build_frames(cfg):
    """(atoms_list wrapped, meta list). meta[k]: stage/T/rho/data_frame/orbit_deg."""
    melt = Trajectory(cfg.melt_traj)
    quench = Trajectory(cfg.quench_traj)
    atoms_list, meta = [], []

    def add(a, stage):
        atoms_list.append(wrap_molecules(a))
        meta.append({"stage": stage, "T": temperature(a), "rho": density(a),
                     "data_frame": len(atoms_list) - 1, "orbit_deg": 0.0})

    for i in range(0, len(melt), cfg.melt_stride):
        add(melt[i], "Fusion / equilibrage")
    for i in range(len(quench)):
        add(quench[i], "Trempe 500 -> 150 K")
    last = quench[len(quench) - 1]
    for _ in range(cfg.hold):
        add(last, "Verre @ 150 K")
    # turntable: reuse the LAST data frame, only the camera angle changes
    last_data = len(atoms_list) - 1
    if cfg.orbit and cfg.orbit_frames:
        for j in range(cfg.orbit_frames):
            meta.append({"stage": "Verre @ 150 K — vue tournante",
                         "T": temperature(last), "rho": density(last),
                         "data_frame": last_data,
                         "orbit_deg": cfg.orbit * j / cfg.orbit_frames})
    return atoms_list, meta


# ---------------- OVITO rendering ----------------
def make_renderer(cfg):
    from ovito.vis import TachyonRenderer
    if cfg.renderer == "ospray":
        from ovito.vis import OSPRayRenderer
        return OSPRayRenderer(ambient_occlusion_samples=cfg.ao_samples if cfg.ao else 0)
    if cfg.renderer == "opengl":
        from ovito.vis import OpenGLRenderer
        return OpenGLRenderer()  # needs a GL context; may fail fully headless
    return TachyonRenderer(ambient_occlusion=cfg.ao, shadows=cfg.shadows)


def render(cfg, extxyz, meta, frame_dir):
    from ovito.io import import_file
    from ovito.vis import Viewport
    from ovito.modifiers import CreateBondsModifier, DeleteSelectedModifier, SelectTypeModifier

    pipeline = import_file(extxyz)
    pipeline.add_to_scene()

    if cfg.hydrogens == "hide":
        pipeline.modifiers.append(SelectTypeModifier(property="Particle Type", types={"H"}))
        pipeline.modifiers.append(DeleteSelectedModifier())

    def style(frame, data):
        types = data.particles_.particle_types_
        present = {t.name for t in types.types}
        for name, (col, rad) in ELEM.items():
            if name in present:
                mt = types.type_by_name_(name)
                mt.color, mt.radius = col, rad * cfg.radius_scale
    pipeline.modifiers.append(style)

    if cfg.bonds:
        b = CreateBondsModifier(cutoff=cfg.bond_cutoff)
        b.vis.width = cfg.bond_width
        pipeline.modifiers.append(b)

    cv = pipeline.source.data.cell.vis
    cv.enabled = True
    cv.line_width = cfg.cell_width
    cv.rendering_color = cfg.cell_color

    base_dir = cfg.camera_dir or VIEWS[cfg.view]
    vp = Viewport(type=Viewport.Type.Perspective, camera_dir=base_dir)
    vp.zoom_all((cfg.width, cfg.height))  # frame 0 = biggest box -> compaction visible

    renderer = make_renderer(cfg)
    for k, m in enumerate(meta):
        png = os.path.join(frame_dir, f"f{k:04d}.png")
        if cfg.resume and os.path.exists(png):
            continue
        if m["orbit_deg"]:  # turntable: rotate camera and reframe the fixed glass
            vp.camera_dir = rot_z(base_dir, m["orbit_deg"])
            vp.zoom_all((cfg.width, cfg.height))
        vp.render_image(filename=png, size=(cfg.width, cfg.height),
                        frame=m["data_frame"], background=cfg.background, renderer=renderer)
        if k % 15 == 0:
            print(f"  frame {k}/{len(meta)}", flush=True)


# ---------------- titles + encode ----------------
def title_frames(cfg, meta, frame_dir, titled_dir):
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib import font_manager
    try:
        fp = font_manager.findfont("DejaVu Sans")
        f1, f2 = ImageFont.truetype(fp, 22), ImageFont.truetype(fp, 18)
    except Exception:
        f1 = f2 = ImageFont.load_default()
    txt_col = (240, 240, 245) if cfg.style == "dark" else (18, 18, 24)
    stroke = (0, 0, 0) if cfg.style == "dark" else (255, 255, 255)
    for k, m in enumerate(meta):
        img = Image.open(os.path.join(frame_dir, f"f{k:04d}.png")).convert("RGB")
        d = ImageDraw.Draw(img)
        tl = f"{m['T']:.0f} K" if m["T"] is not None else "—"
        l1 = "Sorbitol — melt-quench (rendu OVITO)"
        l2 = f"{m['stage']}   |   T = {tl}   ρ = {m['rho']:.3f} g/cm³"
        for txt, font, y in ((l1, f1, 10), (l2, f2, 38)):
            d.text((16, y), txt, font=font, fill=txt_col, stroke_width=2, stroke_fill=stroke)
        img.save(os.path.join(titled_dir, f"f{k:04d}.png"))


def encode_mp4(cfg, titled_dir, out):
    ff = shutil.which("ffmpeg")
    if not ff:
        print("  ffmpeg not found; skipping MP4"); return
    cmd = [ff, "-y", "-framerate", str(cfg.fps), "-i", os.path.join(titled_dir, "f%04d.png"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(cfg.crf),
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", out]
    subprocess.run(cmd, check=True, capture_output=True)
    print(f"wrote {out}  ({os.path.getsize(out)/1e6:.2f} MB)")


def encode_gif(cfg, meta, titled_dir, out):
    from PIL import Image
    frames = []
    for k in range(0, len(meta), cfg.gif_stride):  # sample frames to keep the GIF light
        im = Image.open(os.path.join(titled_dir, f"f{k:04d}.png")).convert("RGB")
        if cfg.gif_width and im.width != cfg.gif_width:
            im = im.resize((cfg.gif_width, round(im.height * cfg.gif_width / im.width)))
        frames.append(im.convert("P", palette=Image.ADAPTIVE, colors=256))
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=round(1000 / cfg.fps * cfg.gif_stride), loop=0, optimize=True)
    print(f"wrote {out}  ({os.path.getsize(out)/1e6:.2f} MB)")


# ---------------- CLI ----------------
def parse():
    p = argparse.ArgumentParser(description="Configurable OVITO melt-quench video.")
    p.add_argument("--fmt", choices=["mp4", "gif", "both"], default="both")
    p.add_argument("--out", default="figures/animations/sorbitol_melt_quench_ovito",
                   help="output path without extension")
    p.add_argument("--width", type=int, default=900)
    p.add_argument("--height", type=int, default=900)
    p.add_argument("--gif-width", type=int, default=620, help="downscale width for the GIF")
    p.add_argument("--gif-stride", type=int, default=1, help="keep 1 GIF frame every N (lighter GIF; MP4 unaffected)")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--crf", type=int, default=18, help="x264 quality (lower=better, 18-23)")
    p.add_argument("--view", choices=list(VIEWS), default="iso")
    p.add_argument("--camera-dir", default=None, help='override, e.g. "-1.3,-2,-1.1"')
    p.add_argument("--orbit", type=float, default=360.0, help="turntable degrees (0=off)")
    p.add_argument("--orbit-frames", type=int, default=48)
    p.add_argument("--cell-width", type=float, default=0.6, help="box tube thickness (Å)")
    p.add_argument("--cell-color", default="0.55,0.55,0.62")
    p.add_argument("--hydrogens", choices=["show", "hide"], default="show")
    p.add_argument("--no-bonds", dest="bonds", action="store_false")
    p.add_argument("--bond-width", type=float, default=0.16)
    p.add_argument("--bond-cutoff", type=float, default=1.75)
    p.add_argument("--radius-scale", type=float, default=1.0)
    p.add_argument("--style", choices=["dark", "light"], default="dark")
    p.add_argument("--background", default=None, help='override, e.g. "0.09,0.09,0.11"')
    p.add_argument("--renderer", choices=["tachyon", "ospray", "opengl"], default="tachyon")
    p.add_argument("--ao-samples", type=int, default=12)
    p.add_argument("--no-ao", dest="ao", action="store_false")
    p.add_argument("--no-shadows", dest="shadows", action="store_false")
    p.add_argument("--melt-stride", type=int, default=4)
    p.add_argument("--hold", type=int, default=6)
    p.add_argument("--melt-traj", default="runs/phase3/sorbitol_melt_npt.traj")
    p.add_argument("--quench-traj", default="runs/phase3c/sorbitol_quench_r20.traj")
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--export-extxyz", default=None, help="also save the frames as extXYZ (for OVITO GUI)")
    cfg = p.parse_args()
    cfg.camera_dir = tuple(float(x) for x in cfg.camera_dir.split(",")) if cfg.camera_dir else None
    cfg.cell_color = tuple(float(x) for x in cfg.cell_color.split(","))
    if cfg.background:
        cfg.background = tuple(float(x) for x in cfg.background.split(","))
    else:
        cfg.background = (0.09, 0.09, 0.11) if cfg.style == "dark" else (0.96, 0.96, 0.97)
    return cfg


def main():
    cfg = parse()
    tag = hashlib.md5(repr(sorted(vars(cfg).items())).encode()).hexdigest()[:10]
    frame_dir = os.path.join(WORK, tag)
    titled_dir = os.path.join(WORK, tag + "_titled")
    for d in (frame_dir, titled_dir):
        os.makedirs(d, exist_ok=True)

    atoms_list, meta = build_frames(cfg)
    extxyz = os.path.join(frame_dir, "frames.extxyz")
    if not (cfg.resume and os.path.exists(extxyz)):
        write(extxyz, atoms_list, format="extxyz")
    if cfg.export_extxyz:
        write(cfg.export_extxyz, atoms_list, format="extxyz")
        print(f"exported {cfg.export_extxyz} (open in OVITO desktop for interactive view)")

    print(f"{len(meta)} output frames (tag {tag}); rendering...", flush=True)
    render(cfg, extxyz, meta, frame_dir)
    title_frames(cfg, meta, frame_dir, titled_dir)

    os.makedirs(os.path.dirname(cfg.out) or ".", exist_ok=True)
    if cfg.fmt in ("mp4", "both"):
        encode_mp4(cfg, titled_dir, cfg.out + ".mp4")
    if cfg.fmt in ("gif", "both"):
        encode_gif(cfg, meta, titled_dir, cfg.out + ".gif")


if __name__ == "__main__":
    main()
