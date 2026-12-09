"""Shared matplotlib styling and I/O for the ``utils/plot_*.py`` figure scripts.

Colours are the dataviz reference categorical palette (light mode), used in
fixed slot order and always paired with a distinct marker and a legend, so
series identity never rests on colour alone.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[1]
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
SERIES_MARKERS = ["o", "s", "^", "D", "v"]
TEXT_COLOR = "#2d2d2b"
GRID_COLOR = "#e4e3dd"
SURFACE_COLOR = "#fcfcfb"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE_COLOR,
            "axes.facecolor": SURFACE_COLOR,
            "axes.edgecolor": GRID_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "text.color": TEXT_COLOR,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 2.0,
            "lines.markersize": 6,
            "font.size": 9,
            "legend.frameon": False,
        }
    )


def load_sweep_status(sweep_dir: Path) -> dict:
    return json.loads((sweep_dir / "sweep_status.json").read_text())


def validity_label(sweep_dir: Path, status: dict) -> str:
    """Result-scope label from the first run's config (scientific-validity policy)."""
    first = sweep_dir / status["runs"][0]["config_path"]
    cfg = json.loads(first.read_text())
    seeds = sorted({entry["seed"] for entry in status["runs"]})
    label = cfg["experiment"]["validity_label"]
    if label == "paper-faithful":
        label = "paper-accurate" if len(seeds) >= 3 else "preliminary"
    if "reduced" in status["spec"]["name"]:
        label += ", partial (reduced compute)"
    return f"{label}; {len(seeds)} seeds"


def save_figure(figure, sweep_dir: Path, sweep_name: str, stem: str) -> list[Path]:
    """Save to ``<sweep_dir>/figures/`` and ``results/<sweep_name>/``."""
    paths = [
        sweep_dir / "figures" / f"{stem}.png",
        PAPER_DIR / "results" / sweep_name / f"{stem}.png",
    ]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return paths
