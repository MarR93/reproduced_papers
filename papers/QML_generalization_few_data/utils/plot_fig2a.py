"""Paper Fig. 2a: phase map of the trained QCNN on the uniform test grid.

One panel per completed run of the sweep (all seeds, so no run is
cherry-picked). Each test point of ``test_predictions.csv`` is drawn at
``(J1, J2)``: correctly classified points small and gray, misclassified
points larger and colored by their **true** phase. The training points
(``metrics.json`` ``train_points``) are drawn as black crosses and the
analytic phase boundaries as thin lines.

Usage, from the paper folder::

    python utils/plot_fig2a.py outdir/sweeps/<fig2a sweep> --name fig2a \\
        --scope "n = 16, N = 30, 10000 test points, 3 seeds"
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT_DIR.parents[1]), str(PROJECT_DIR)]

import matplotlib.pyplot as plt  # noqa: E402
from lib.hamiltonian import PHASE_NAMES  # noqa: E402
from lib.plotting import SERIES_COLORS, save_figure, stamp_scope  # noqa: E402
from lib.summary import load_metrics  # noqa: E402

CORRECT_COLOR = "#d6d6d6"
BOUNDARY_COLOR = "#6b6b6b"


def draw_boundaries(axes) -> None:
    """Analytic boundaries: J2 = J1 - 1, J2 = -J1 - 1, and J2 = 1 for |J1| <= 2."""
    j1 = np.linspace(-4, 4, 2)
    for line in (j1 - 1, -j1 - 1):
        axes.plot(j1, line, color=BOUNDARY_COLOR, linewidth=0.8)
    axes.plot([-2, 2], [1, 1], color=BOUNDARY_COLOR, linewidth=0.8)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--scope", required=True)
    args = parser.parse_args(argv)

    status = json.loads((args.sweep_dir / "sweep_status.json").read_text())
    runs = [run for run in status["runs"] if run["status"] == "COMPLETED"]
    figure, panels = plt.subplots(
        1, len(runs), figsize=(4.2 * len(runs), 4.6), dpi=150, squeeze=False
    )
    for panel, run in zip(panels[0], runs):
        run_dir = args.sweep_dir / run["run_dir"]
        with (run_dir / "test_predictions.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        j1 = np.array([float(row["j1"]) for row in rows])
        j2 = np.array([float(row["j2"]) for row in rows])
        label = np.array([int(row["label"]) for row in rows])
        predicted = np.array([int(row["predicted_shots"]) for row in rows])
        wrong = predicted != label
        panel.scatter(j1[~wrong], j2[~wrong], s=1.5, color=CORRECT_COLOR, linewidths=0)
        for phase, name in enumerate(PHASE_NAMES):
            mask = wrong & (label == phase)
            panel.scatter(
                j1[mask],
                j2[mask],
                s=5,
                color=SERIES_COLORS[phase],
                linewidths=0,
                label=f"misclassified, true {name}",
            )
        train = load_metrics(run_dir / "metrics.json")["train_points"]
        panel.scatter(
            train["j1"],
            train["j2"],
            marker="x",
            s=22,
            color="black",
            linewidths=1,
            label="training point",
        )
        draw_boundaries(panel)
        panel.set_xlim(-4, 4)
        panel.set_ylim(-4, 4)
        panel.set_aspect("equal")
        panel.set_xlabel("J1")
        panel.set_title(
            f"seed {run['seed']}: test accuracy {1 - wrong.mean():.3f} (8192 shots)",
            fontsize=9,
        )
    panels[0][0].set_ylabel("J2")
    handles, labels = panels[0][0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        frameon=False,
        fontsize=8,
        loc="lower center",
        ncol=len(labels),
        markerscale=2.5,
        bbox_to_anchor=(0.5, 0.04),
    )
    figure.suptitle("QCNN phase map on 10000 uniform test points (paper Fig. 2a)")
    figure.subplots_adjust(bottom=0.24, top=0.86, wspace=0.25)
    stamp_scope(figure, args.scope)
    paths = save_figure(
        figure, f"{args.name}.png", [args.sweep_dir, PROJECT_DIR / "results"]
    )
    print("saved", *paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
