"""mdtools — reusable building blocks for the amorphous-solids MD pipeline.

Keep *logic* here as small, typed, well-documented functions; keep the files in
``scripts/`` thin (parse args, call these, save outputs). Each phase of the
roadmap reuses these instead of copy-pasting code.
"""

__all__ = [
    "environment",
    "potentials",
    "seeds",
    "io_utils",
    "build",
    "optimize",
    "geometry",
    "crystal",
    "md",
    "amorphous",
    # Phase 3.5 — glass-transition estimation
    "tg",
    # Phase 4 — differential analysis toolbox
    "trajutils",
    "stats",
    "structure",
    "dynamics",
    "landscape",
    "freevolume",
    "hbonds",
    # Phase 5 — paired pressure-treatment
    "pressure",
]
