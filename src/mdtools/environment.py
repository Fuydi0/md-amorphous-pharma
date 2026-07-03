"""Environment / hardware introspection.

Before trusting any simulation we confirm the basics: that PyTorch actually
sees the GPU, how much VRAM is free (the binding constraint on this 16 GB card),
and which library versions produced a result. This snapshot gets saved next to
every run for reproducibility.
"""
from __future__ import annotations

import platform
from typing import Any


def gpu_report() -> dict[str, Any]:
    """Collect a JSON-serializable snapshot of the compute environment.

    ``torch`` is imported lazily so this module is importable even before the
    CUDA stack is installed (useful while scaffolding the project).
    """
    import torch

    report: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        report.update(
            {
                "gpu_name": props.name,
                "gpu_total_gb": round(props.total_memory / 1024**3, 2),
                "gpu_free_gb": round(free_bytes / 1024**3, 2),
                "gpu_compute_capability": f"{props.major}.{props.minor}",
            }
        )
    return report


def print_gpu_report(report: dict[str, Any] | None = None) -> dict[str, Any]:
    """Pretty-print and return the environment snapshot."""
    report = report or gpu_report()
    print("=== Environment ===")
    for key, value in report.items():
        print(f"  {key:22s}: {value}")
    if not report.get("cuda_available"):
        print("  !! CUDA not visible to PyTorch — MACE would fall back to CPU (very slow).")
    return report
