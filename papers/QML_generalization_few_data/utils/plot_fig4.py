"""Paper Fig. 4: testing error against inverse training error along optimization.

Each completed run of the sweep contributes its recorded trajectory
(``metrics.json`` ``trajectory``: training and test infidelity every
``record_every`` sweeps). Color = training-set size N, marker = n. Errors
are the paper's squared trace distance, ``4 (1 - |<phi|V psi>|^2)``.

A Phase 4 ``photonic_compile`` sweep is plotted the same way, with the mode
count ``m`` in place of ``n`` and the title marked as the MerLin adaptation.

Usage, from the paper folder::

    python utils/plot_fig4.py outdir/sweeps/<fig4 sweep> --name fig4 \\
        --scope "partial (n = 10, 14 of the paper's 10-40), 5 seeds"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT_DIR.parents[1]), str(PROJECT_DIR)]

from lib.plotting import (  # noqa: E402
    MARKERS,
    SERIES_COLORS,
    new_axes,
    save_figure,
    stamp_scope,
)
from lib.summary import load_metrics  # noqa: E402

TRACE_DISTANCE_FACTOR = 4.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--scope", required=True)
    args = parser.parse_args(argv)

    status = json.loads((args.sweep_dir / "sweep_status.json").read_text())
    runs = [
        load_metrics(args.sweep_dir / run["metrics_path"])
        for run in status["runs"]
        if run["status"] == "COMPLETED"
    ]
    photonic = {run["experiment"] for run in runs} == {"photonic_compile"}
    size_key, size_label = ("n_modes", "m") if photonic else ("n_qubits", "n")
    n_train_values = sorted({run["n_train"] for run in runs})
    n_qubit_values = sorted({run[size_key] for run in runs})
    figure, axes = new_axes()
    labelled = set()
    floor = 1e-16
    for run in runs:
        trajectory = run["trajectory"]
        train = TRACE_DISTANCE_FACTOR * np.array([p["train_loss"] for p in trajectory])
        test = TRACE_DISTANCE_FACTOR * np.array([p["test_loss"] for p in trajectory])
        color = SERIES_COLORS[n_train_values.index(run["n_train"])]
        marker = MARKERS[n_qubit_values.index(run[size_key])]
        key = (run["n_train"], run[size_key])
        axes.plot(
            1.0 / np.maximum(train, floor),
            np.maximum(test, floor),
            color=color,
            marker=marker,
            markersize=3,
            linewidth=1,
            alpha=0.7,
            label=None if key in labelled else f"N = {key[0]}, {size_label} = {key[1]}",
        )
        labelled.add(key)
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlabel("1 / training error")
    axes.set_ylabel("Testing error")
    axes.set_title(
        "Near-teacher photonic interferometer learning (MerLin adaptation of Fig. 4)"
        if photonic
        else "Near-solution QFT compiling (paper Fig. 4)"
    )
    axes.legend(frameon=False, fontsize=8)
    stamp_scope(figure, args.scope)
    paths = save_figure(
        figure, f"{args.name}.png", [args.sweep_dir, PROJECT_DIR / "results"]
    )
    print("saved", *paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
