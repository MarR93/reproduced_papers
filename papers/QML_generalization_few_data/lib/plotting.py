"""Shared figure conventions for the reproduction plots.

Colors are the first four categorical slots of the dataviz skill's validated
reference palette (light mode), assigned in fixed order. Every figure carries
a result-scope label (scientific-validity policy) in its corner.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
TEXT_SECONDARY = "#6b6b6b"
GRID_COLOR = "#e4e4e4"
MARKERS = ("o", "s", "^", "D")


def new_axes(width: float = 6.4, height: float = 4.4):
    """Figure and axes with a recessive grid and no top/right spines."""
    figure, axes = plt.subplots(figsize=(width, height), dpi=150)
    axes.grid(True, color=GRID_COLOR, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    return figure, axes


def stamp_scope(figure, scope: str) -> None:
    """Write the result-scope label (for example ``partial``) bottom right."""
    figure.text(
        0.99,
        0.01,
        scope,
        ha="right",
        va="bottom",
        fontsize=7,
        color=TEXT_SECONDARY,
        style="italic",
    )


def save_figure(figure, name: str, output_dirs: list[Path]) -> list[Path]:
    """Save ``name`` (PNG) into every directory and close the figure."""
    paths = []
    for directory in output_dirs:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / name
        figure.savefig(path, bbox_inches="tight")
        paths.append(path)
    plt.close(figure)
    return paths
