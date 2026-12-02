"""Matplotlib house style shared by every figure in the repository.

Categorical colours follow a validated colour-blind-safe order (blue, orange, aqua,
then yellow, magenta, green, violet); series keep their colour wherever they appear.
Text stays in neutral ink, grids are recessive, lines are 2 px, and every multi-series
figure has a legend.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from cycler import cycler

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
MAGENTA = "#e87ba4"
GREEN = "#008300"
VIOLET = "#6250d6"
SERIES = (BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET)

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"
GRID = "#d9d8d4"

SPARTA = BLUE
"""Sparta's series, everywhere."""
SAIYANS = ORANGE
"""The Saiyans' series, everywhere."""
SEQUENTIAL = "Blues"
"""One-hue colour map for magnitudes (success probabilities, R0 surfaces)."""


def use_style() -> None:
    """A clean, consistent style for every figure in the repository."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": INK_SECONDARY,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.alpha": 0.6,
            "grid.linewidth": 0.6,
            "lines.linewidth": 2.0,
            "lines.markersize": 6,
            "font.size": 10,
            "legend.frameon": False,
            "axes.prop_cycle": cycler(color=list(SERIES)),
            "svg.hashsalt": "warriorcaste",
        }
    )


def bc(year: float, _pos: object = None) -> str:
    """Tick label for a model year (negative = BC)."""
    y = int(round(year))
    return f"{-y} BC" if y < 0 else f"AD {y}"
