"""Query-matched control (B3): test ROC AUC along training vs cumulative queries.

Reads every completed run's ``trajectory_eval.csv`` (test metrics at
checkpoints, not counted as training queries) and plots, per ansatz, the median
over seeds of test ROC AUC against cumulative off-diagonal training queries for
the full kernel and k in {16, 8, 4} at s = 1. A sub-kernel curve above the full
kernel curve at equal queries means sub-sampling beats simply training the full
kernel for fewer iterations. Writes ``accuracy_vs_queries.png`` to the sweep's
``figures/`` folder and to ``results/<sweep_name>/``.

Usage (from the repository root)::

    .venv/bin/python papers/QKA_subsampling/utils/plot_accuracy_vs_queries.py \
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
    SERIES_MARKERS,
    apply_style,
    load_sweep_status,
    save_figure,
    validity_label,
)

SHOWN_SIZES = ("full", "16", "8", "4")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep_dir", type=Path)
    args = parser.parse_args()
    sweep_dir = args.sweep_dir.resolve()
    status = load_sweep_status(sweep_dir)
    name = status["spec"]["name"]
    trajectories = defaultdict(list)
    for entry in status["runs"]:
        candidate = entry["candidate"]
        size = str(candidate["subkernel_size"])
        if (
            entry["status"] != "COMPLETED"
            or int(candidate["num_subkernels"]) != 1
            or size not in SHOWN_SIZES
        ):
            continue
        path = sweep_dir / entry["run_dir"] / "trajectory_eval.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing: run the sweep with evaluation.trajectory_eval_every > 0"
            )
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        trajectories[(candidate["ansatz"], size)].append(
            (
                np.array([float(r["cumulative_queries_offdiag"]) for r in rows]),
                np.array([float(r["roc_auc"]) for r in rows]),
            )
        )
    apply_style()
    ansatze = sorted({key[0] for key in trajectories})
    figure, axes = plt.subplots(
        1, len(ansatze), figsize=(5.2 * len(ansatze), 3.8), sharey=True, squeeze=False
    )
    for column, ansatz in enumerate(ansatze):
        axis = axes[0, column]
        for slot, size in enumerate(SHOWN_SIZES):
            runs = trajectories.get((ansatz, size))
            if not runs:
                continue
            length = min(len(queries) for queries, _ in runs)
            queries = np.median(np.stack([q[:length] for q, _ in runs]), axis=0)
            roc = np.median(np.stack([r[:length] for _, r in runs]), axis=0)
            axis.plot(
                queries,
                roc,
                color=SERIES_COLORS[slot],
                marker=SERIES_MARKERS[slot],
                markersize=4,
                linewidth=1.5,
                label="full kernel" if size == "full" else f"k = {size}, s = 1",
            )
        axis.set_xscale("log")
        axis.set_xlabel("cumulative training queries (k(k-1)/2 per evaluation)")
        axis.set_title(f"{ansatz}: test ROC AUC along training (median over seeds)")
    axes[0, 0].set_ylabel("test ROC AUC (checkpoint)")
    axes[0, -1].legend(loc="lower right")
    figure.suptitle(f"{name} ({validity_label(sweep_dir, status)})")
    figure.tight_layout()
    for path in save_figure(figure, sweep_dir, name, "accuracy_vs_queries"):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
