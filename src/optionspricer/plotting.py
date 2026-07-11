"""One look for every chart in the notebooks."""

from typing import Any

import matplotlib.pyplot as plt
from cycler import cycler

INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"

# Chosen to stay distinguishable with colour-blind vision, in this order.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
# One hue from light to dark, for series with a natural order such as expiry.
BLUES = ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")


def use_style() -> None:
    """Apply the style to every chart made afterwards."""
    plt.rcParams.update(
        {
            "figure.figsize": (8, 4.5),
            "figure.dpi": 110,
            "figure.constrained_layout.use": True,
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 10.5,
            "text.color": INK,
            "axes.titlesize": 12.5,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": "#c2c2c2",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.prop_cycle": cycler(color=[BLUE, ORANGE, AQUA, YELLOW]),
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.minor.size": 0,
            "ytick.minor.size": 0,
            "lines.linewidth": 1.8,
            "lines.solid_capstyle": "round",
            "lines.markersize": 7,
            "lines.markeredgecolor": "white",
            "lines.markeredgewidth": 1.2,
            "legend.frameon": False,
            "legend.labelcolor": MUTED,
        }
    )


def reference_line(ax: Any, label: str, *, x: float | None = None, y: float | None = None) -> None:
    """Draw a dashed line at a known value, named outside the plot for y or at the top for x."""
    style = {"color": MUTED, "linewidth": 1.2, "linestyle": (0, (5, 3)), "zorder": 1.5}
    if y is not None:
        ax.axhline(y, **style)
        ax.annotate(
            label, (1, y), xycoords=("axes fraction", "data"), xytext=(6, 0),
            textcoords="offset points", ha="left", va="center", color=MUTED, fontsize=9.5,
        )  # fmt: skip
    if x is not None:
        ax.axvline(x, **style)
        ax.annotate(
            label, (x, 1), xycoords=("data", "axes fraction"), xytext=(4, 0),
            textcoords="offset points", ha="left", va="top", color=MUTED, fontsize=9.5,
        )  # fmt: skip


def end_label(ax: Any, text: str, x: float, y: float) -> None:
    """Name a line beside its last point."""
    ax.annotate(
        text, (x, y), xytext=(7, 0), textcoords="offset points", ha="left", va="center",
        color=MUTED, fontsize=9.5, annotation_clip=False,
    )  # fmt: skip
