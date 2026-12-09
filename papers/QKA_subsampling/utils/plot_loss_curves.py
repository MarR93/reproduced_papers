"""Figs. 4-7 analogue (E11): min-max normalised recorded training loss vs iteration.

For each ansatz, plots the median over seeds of the per-run min-max normalised
recorded loss (``iterations.csv``) for the full kernel and every k at s = 1,
the paper's presentation. The recorded loss of a sub-kernel run is measured on
its current sub-kernel(s), as in the paper. Writes ``loss_curves.png`` to the
sweep's ``figures/`` folder and to ``results/<sweep_name>/``.

Usage (from the repository root)::

    .venv/bin/python papers/QKA_subsampling/utils/plot_loss_curves.py \
        papers/QKA_subsampling/outdir/sweep_<id>
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from plot_style import (  # noqa: E402
    SERIES_COLORS,
    apply_style,
    load_sweep_status,
    save_figure,
    validity_label,
)


def normalised_losses(path: Path) -> np.ndarray:
    with path.open() as handle:
        losses = np.array([float(row["loss"]) for row in csv.DictReader(handle)])
    span = losses.max() - losses.min()
    return (losses - losses.min()) / span if span > 0 else np.zeros_like(losses)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep_dir", type=Path)
    args = parser.parse_args()
    sweep_dir = args.sweep_dir.resolve()
    status = load_sweep_status(sweep_dir)
    name = status["spec"]["name"]
    curves = defaultdict(list)
    for entry in status["runs"]:
        candidate = entry["candidate"]
        if entry["status"] != "COMPLETED" or int(candidate["num_subkernels"]) != 1:
            continue
        curves[(candidate["ansatz"], str(candidate["subkernel_size"]))].append(
            normalised_losses(sweep_dir / entry["run_dir"] / "iterations.csv")
        )
    apply_style()
    ansatze = sorted({key[0] for key in curves})
    sizes = sorted(
        {key[1] for key in curves},
        key=lambda k: (k != "full", -int(k) if k != "full" else 0),
    )
    figure, axes = plt.subplots(
        1, len(ansatze), figsize=(5.2 * len(ansatze), 3.6), sharey=True, squeeze=False
    )
    for column, ansatz in enumerate(ansatze):
        axis = axes[0, column]
        for slot, size in enumerate(sizes):
            runs = curves.get((ansatz, size))
            if not runs:
                continue
            length = min(len(run) for run in runs)
            median = np.median(np.stack([run[:length] for run in runs]), axis=0)
            axis.plot(
                np.arange(1, length + 1),
                median,
                color=SERIES_COLORS[slot % len(SERIES_COLORS)],
                linewidth=1.5 if size == "full" else 1.0,
                label="full kernel" if size == "full" else f"k = {size}, s = 1",
            )
        axis.set_title(
            f"{ansatz}: normalised recorded loss (median of {len(runs)} seeds)"
        )
        axis.set_xlabel("optimiser iteration")
    axes[0, 0].set_ylabel("min-max normalised loss")
    axes[0, -1].legend(loc="upper right")
    figure.suptitle(f"{name} ({validity_label(sweep_dir, status)})")
    figure.tight_layout()
    for path in save_figure(figure, sweep_dir, name, "loss_curves"):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
