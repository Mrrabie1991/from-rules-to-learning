"""Shared look and window handling for the Matplotlib demos."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.axes import Axes
from matplotlib.figure import Figure

# Categorical colours, chosen to stay distinguishable with colour vision deficiency.
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"

SURFACE = "#ffffff"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"

RC_PARAMS = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": MUTED,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "lines.linewidth": 2,
    "lines.solid_capstyle": "round",
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": TEXT,
    "legend.frameon": False,
    "font.size": 10,
}


def scatter(ax: Axes, x, y, color: str, label: str | None = None, marker: str = "o", size=38):
    """Draw points with a thin surface-coloured ring so that overlaps stay readable."""
    return ax.scatter(
        x, y, s=size, c=color, marker=marker, label=label, edgecolors=SURFACE, linewidths=0.8
    )


def present(
    title: str,
    size: tuple[float, float],
    draw: Callable[[Figure, int], None],
    frames: int,
    interval_ms: int,
    save_path: Path | None = None,
) -> None:
    """Show ``draw`` as an animation, or save its last frame when ``save_path`` is given.

    ``draw`` receives a cleared figure and a frame index from 0 to ``frames - 1``.
    """
    with plt.rc_context(RC_PARAMS):
        figure = plt.figure(figsize=size, layout="constrained")

        if save_path is not None:
            draw(figure, frames - 1)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(save_path, dpi=200)
            plt.close(figure)
            print(f"Saved {save_path}")
            return

        if figure.canvas.manager is not None:
            figure.canvas.manager.set_window_title(title)

        def update(frame: int):
            figure.clear()
            draw(figure, frame)
            return []

        # Keep a reference: the animation stops if it is garbage collected.
        animation = FuncAnimation(
            figure, update, frames=frames, interval=interval_ms, repeat=False, blit=False
        )
        plt.show()
        del animation
