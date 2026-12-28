"""Unified publication-grade matplotlib styling shared across all report figures.

Palette matches app/streamlit_app.py (light studio canvas, deep emerald accent,
desaturated slate ink, top/right spines removed, zero chartjunk).
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

INK = "#0f172a"
SLATE = "#475569"
MUTED = "#94a3b8"
GRID = "#e2e8f0"
BG = "#ffffff"
ACCENT = "#0f766e"
ACCENT_SOFT = "#5eead4"
CORAL = "#c2413b"
NAVY = "#334e68"

EMOTION_COLORS = {
    "sadness": "#3b6ea5",
    "joy": "#0f766e",
    "love": "#a3477c",
    "anger": "#c2413b",
    "fear": "#5b5ea6",
    "surprise": "#b46d1f",
}


def apply_studio_style() -> None:
    """Apply clean editorial matplotlib defaults."""
    mpl.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "savefig.dpi": 220,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.8,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.titlepad": 10,
        "axes.labelsize": 9.5,
        "axes.labelcolor": SLATE,
        "axes.labelpad": 6,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "grid.alpha": 0.8,
        "legend.frameon": False,
        "legend.fontsize": 8.8,
        "text.color": INK,
    })


def clean_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Remove top/right spines and apply subtle dashed gridlines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.65, color=GRID, alpha=0.85)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)
