"""Matplotlib log-log roofline plot generator constrained under 200 KB per PNG."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class RooflinePoint:
    """Single kernel measurement plotted on the log-log roofline."""

    label: str
    arithmetic_intensity: float
    achieved_gflops: float
    series: str
    arrow_to: tuple[float, float] | None = None


def plot_roofline(
    *,
    out_path: Path,
    title: str,
    peak_bw_gb_s: float,
    peak_tflops: float,
    points: list[RooflinePoint],
    max_bytes: int = 200 * 1024,
) -> Path:
    """Render a clean log-log roofline PNG and assert size <= 200 KB."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    peak_gflops = peak_tflops * 1000.0
    ridge_ai = peak_gflops / max(1e-6, peak_bw_gb_s)

    ais = np.logspace(-2, 3.5, 400)
    ceiling = np.minimum(peak_bw_gb_s * ais, peak_gflops)

    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=112)
    ax.loglog(ais, ceiling, color="#1f2937", linewidth=2.2, label="Empirical Roofline")
    ax.axvline(
        ridge_ai,
        color="#6b7280",
        linestyle="--",
        linewidth=1.1,
        label=f"Ridge ({ridge_ai:.1f} FLOP/B)",
    )

    palette = {
        "eager": "#9ca3af",
        "torch.compile": "#2563eb",
        "triton": "#059669",
        "helion": "#d97706",
        "cuda_cal": "#7c3aed",
        "agent": "#dc2626",
        "pre_change": "#ef4444",
        "post_change": "#10b981",
    }
    markers = {
        "eager": "o",
        "torch.compile": "s",
        "triton": "^",
        "helion": "D",
        "cuda_cal": "P",
        "agent": "X",
        "pre_change": "v",
        "post_change": "^",
    }

    plotted_series: set[str] = set()
    offsets = [
        (-16, 22),
        (16, 24),
        (18, 4),
        (18, -16),
        (-16, -20),
        (16, -34),
        (-16, 4),
    ]
    for idx, pt in enumerate(points):
        color = palette.get(pt.series, "#111827")
        marker = markers.get(pt.series, "o")
        lbl = pt.series if pt.series not in plotted_series else None
        plotted_series.add(pt.series)
        x_val = max(1e-2, pt.arithmetic_intensity)
        y_val = max(1e-1, pt.achieved_gflops)
        ax.scatter([x_val], [y_val], color=color, marker=marker, s=68, zorder=5, label=lbl)
        ox, oy = offsets[idx % len(offsets)]
        ha = "right" if ox < 0 else "left"
        va = "bottom" if oy > 0 else ("top" if oy < 0 else "center")
        ax.annotate(
            pt.label,
            (x_val, y_val),
            textcoords="offset points",
            xytext=(ox, oy),
            ha=ha,
            va=va,
            fontsize=7.5,
            color="#111827",
            arrowprops={"arrowstyle": "-", "color": "#d1d5db", "lw": 0.6},
        )
        if pt.arrow_to is not None:
            ax.annotate(
                "",
                xy=(max(1e-2, pt.arrow_to[0]), max(1e-1, pt.arrow_to[1])),
                xytext=(x_val, y_val),
                arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.6},
            )

    ax.set_xlabel("Arithmetic Intensity (FLOP / byte)")
    ax.set_ylabel("Achieved Compute Throughput (GFLOP/s)")
    ax.set_title(title)
    ax.set_ylim(top=peak_gflops * 3.8)
    ax.grid(True, which="both", linestyle=":", alpha=0.55)
    ax.legend(loc="lower right", fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, format="png")
    plt.close(fig)

    if out_path.stat().st_size > max_bytes:
        raise ValueError(
            f"Generated roofline PNG exceeds {max_bytes} bytes: {out_path.stat().st_size}"
        )
    return out_path
