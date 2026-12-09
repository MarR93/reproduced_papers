"""Phase 5 figure: test accuracy vs N per n for the compared systems.

Reads a ``results/<name>.json`` written by ``utils/compare_baselines.py``
(no run directories are hard-coded) and draws one panel per n: mean ± sample
std over seeds of test accuracy for each system (at most 4), with the
majority-class reference as a dashed line.

Usage, from the paper folder::

    python utils/plot_baseline_comparison.py results/phase5_comparison.json \\
        --name phase5_comparison --scope "partial: 5 seeds (3 at n = 16)" \\
        --title "QCNN vs fair classical baseline"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT_DIR.parents[1]), str(PROJECT_DIR)]

from lib.plotting import (  # noqa: E402
    GRID_COLOR,
    MARKERS,
    SERIES_COLORS,
    TEXT_SECONDARY,
    save_figure,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("comparison", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--title", required=True)
    args = parser.parse_args(argv)
    comparison = json.loads(args.comparison.read_text())
    labels = list(comparison["systems"])
    if len(labels) > len(SERIES_COLORS):
        raise ValueError(f"At most {len(SERIES_COLORS)} systems per figure")
    sizes = sorted({row["n_qubits"] for row in comparison["table"]})

    figure, axes_row = plt.subplots(
        1, len(sizes), figsize=(3.4 * len(sizes), 3.8), dpi=150, sharey=True
    )
    axes_row = np.atleast_1d(axes_row)
    for axes, n_qubits in zip(axes_row, sizes):
        rows = [row for row in comparison["table"] if row["n_qubits"] == n_qubits]
        train_sizes = [row["n_train"] for row in rows]
        for index, label in enumerate(labels):
            points = [
                (row["n_train"], row["systems"][label]["test_accuracy"])
                for row in rows
                if label in row["systems"]
            ]
            if not points:
                continue
            offset = 1.0 + 0.04 * (index - (len(labels) - 1) / 2)
            axes.errorbar(
                [n_train * offset for n_train, _ in points],
                [value["mean"] for _, value in points],
                yerr=[value["std"] or 0.0 for _, value in points],
                color=SERIES_COLORS[index],
                marker=MARKERS[index],
                markersize=6,
                linewidth=2,
                capsize=3,
                label=label,
            )
        majority = [
            row["trivial_references"]["majority_class"]
            for row in rows
            if "trivial_references" in row
        ]
        if majority:
            axes.axhline(
                majority[0],
                color=TEXT_SECONDARY,
                linestyle="--",
                linewidth=1,
                label="majority class",
            )
        axes.set_xscale("log")
        axes.set_xlim(min(train_sizes) / 1.6, max(train_sizes) * 1.6)
        axes.set_xticks(train_sizes, [str(size) for size in train_sizes])
        axes.minorticks_off()
        axes.set_title(f"n = {n_qubits}")
        axes.set_xlabel("Training-set size N")
        axes.grid(True, color=GRID_COLOR, linewidth=0.8)
        axes.set_axisbelow(True)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
    axes_row[0].set_ylabel("Test accuracy (4 phases)")
    # Panels hold different subsets of systems: collect every legend entry once.
    legend_entries = {}
    for axes in axes_row:
        for handle, label in zip(*axes.get_legend_handles_labels()):
            legend_entries.setdefault(label, handle)
    legend_labels = list(legend_entries)
    handles = list(legend_entries.values())
    figure.legend(
        handles,
        legend_labels,
        loc="lower center",
        ncol=len(legend_labels),
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, -0.06),
    )
    figure.suptitle(args.title)
    figure.text(
        0.99,
        -0.12,
        args.scope,
        ha="right",
        va="bottom",
        fontsize=7,
        color=TEXT_SECONDARY,
        style="italic",
    )
    paths = save_figure(figure, f"{args.name}.png", [PROJECT_DIR / "results"])
    print("saved", *paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
