"""Paper Fig. 3a: minimum training-set size N_min for accurate QFT compilation.

Plots, from the ``compile_success.csv`` written by
``utils/compile_success_table.py`` (run it first), the success fraction at
each planned N as a small multiple per input distribution, with the paper's
N_min(1/8) and N_min(7/8) overlaid as markers. Our planned N grid is coarse,
so the comparison is "does the paper's N_min fall between our last failing
and first succeeding N", which the success curves show directly.

With ``--photonic`` the script plots a Phase 4 ``photonic_compile`` sweep:
sizes are mode counts, the input distributions are ``fock_basis`` and
``haar``, and no paper markers are drawn (the paper has no photonic
counterpart).

Usage, from the paper folder::

    python utils/plot_fig3a.py outdir/sweeps/<fig3a sweep> --name fig3a_near \\
        --scope "substitute protocol (near-solution init), 8 seeds"
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT_DIR.parents[1]), str(PROJECT_DIR)]

import matplotlib.pyplot as plt  # noqa: E402
from lib.paper_values import FIG3A_N_MIN  # noqa: E402
from lib.plotting import (  # noqa: E402
    GRID_COLOR,
    MARKERS,
    SERIES_COLORS,
    save_figure,
    stamp_scope,
)

DISTRIBUTIONS = ("computational_basis", "haar")
TITLES = {"computational_basis": "Computational-basis inputs", "haar": "Haar inputs"}
PHOTONIC_DISTRIBUTIONS = ("fock_basis", "haar")
PHOTONIC_TITLES = {
    "fock_basis": "Two-photon Fock-basis inputs",
    "haar": "Two-photon Haar inputs",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--scope", required=True)
    parser.add_argument(
        "--photonic", action="store_true", help="Phase 4 photonic_compile sweep"
    )
    args = parser.parse_args(argv)
    distributions = PHOTONIC_DISTRIBUTIONS if args.photonic else DISTRIBUTIONS
    titles = PHOTONIC_TITLES if args.photonic else TITLES
    size_label = "m" if args.photonic else "n"

    curves: dict[tuple[str, int], list[tuple[int, float]]] = defaultdict(list)
    with (args.sweep_dir / "compile_success.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["completed"] != row["planned"]:
                raise ValueError(f"Incomplete group in compile_success.csv: {row}")
            key = (row["distribution"], int(row["n_qubits"]))
            curves[key].append(
                (int(row["n_train"]), int(row["success"]) / int(row["completed"]))
            )
    n_values = sorted({n for _, n in curves})
    if len(n_values) > len(SERIES_COLORS):
        raise ValueError(f"At most {len(SERIES_COLORS)} qubit counts per figure")

    figure, panels = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150, sharey=True)
    for panel, distribution in zip(panels, distributions):
        panel.grid(True, color=GRID_COLOR, linewidth=0.8)
        panel.set_axisbelow(True)
        for side in ("top", "right"):
            panel.spines[side].set_visible(False)
        for index, n_qubits in enumerate(n_values):
            points = sorted(curves.get((distribution, n_qubits), []))
            if not points:
                continue
            color = SERIES_COLORS[index]
            panel.plot(
                [p[0] for p in points],
                [p[1] for p in points],
                color=color,
                marker=MARKERS[index],
                markersize=7,
                linewidth=2,
                label=f"{size_label} = {n_qubits}",
            )
            if args.photonic:
                continue
            paper = FIG3A_N_MIN[distribution]
            panel.scatter(
                [paper["1of8"][n_qubits]],
                [1 / 8],
                marker="v",
                s=60,
                color=color,
                edgecolors="white",
                linewidths=1,
                zorder=3,
            )
            panel.scatter(
                [paper["7of8"][n_qubits]],
                [7 / 8],
                marker="^",
                s=60,
                color=color,
                edgecolors="white",
                linewidths=1,
                zorder=3,
            )
        panel.set_xscale("log", base=2)
        panel.set_xlabel("Training-set size N")
        panel.set_title(titles[distribution])
    panels[0].set_ylabel("Fraction of 8 runs with ||U−V||²_F < 1e−5")
    if not args.photonic:
        panels[0].scatter(
            [], [], marker="v", color="#6b6b6b", label="paper N_min (1/8)"
        )
        panels[0].scatter(
            [], [], marker="^", color="#6b6b6b", label="paper N_min (7/8)"
        )
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        frameon=False,
        fontsize=8,
        loc="lower center",
        ncol=len(labels),
        bbox_to_anchor=(0.5, 0.02),
    )
    figure.suptitle(
        "Photonic interferometer learning: success vs training-set size "
        "(MerLin adaptation of Fig. 3a)"
        if args.photonic
        else "QFT compiling: success vs training-set size (paper Fig. 3a)"
    )
    figure.subplots_adjust(bottom=0.25, top=0.85)
    stamp_scope(figure, args.scope)
    paths = save_figure(
        figure, f"{args.name}.png", [args.sweep_dir, PROJECT_DIR / "results"]
    )
    print("saved", *paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
