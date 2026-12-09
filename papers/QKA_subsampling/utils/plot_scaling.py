"""C3 scaling figure: training queries to stop and test ROC AUC vs training-set size m.

Reads ``results/<sweep_name>/grid_table.csv`` (``utils/aggregate_grid.py``) of
an m-scaling sweep (cells carry ``dataset.train_per_class`` in their group) and
plots, per (k, s) and for the full kernel, the mean over seeds of queries to the
stopping point (log-log) and of test ROC AUC (mean ± std). Writes
``scaling.png`` to the sweep's ``figures/`` folder and to
``results/<sweep_name>/``.

Usage (from the repository root)::

    .venv/bin/python papers/QKA_subsampling/utils/plot_scaling.py \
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
    PAPER_DIR,
    SERIES_COLORS,
    SERIES_MARKERS,
    apply_style,
    load_sweep_status,
    save_figure,
    validity_label,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep_dir", type=Path)
    args = parser.parse_args()
    sweep_dir = args.sweep_dir.resolve()
    status = load_sweep_status(sweep_dir)
    name = status["spec"]["name"]
    with (PAPER_DIR / "results" / name / "grid_table.csv").open() as handle:
        rows = [r for r in csv.DictReader(handle) if r["arm"] == "trained_at_stop"]
    series = defaultdict(list)
    for row in rows:
        series[(row["ansatz"], row["k"], row["s"])].append(
            (
                int(row["m"]),
                float(row["queries_to_stop_mean"]),
                float(row["roc_auc_mean"]),
                float(row["roc_auc_std"]),
            )
        )
    order = sorted(series, key=lambda key: (key[1] != "full", key[1], key[2]))
    apply_style()
    figure, (query_axis, roc_axis) = plt.subplots(1, 2, figsize=(10.4, 3.8))
    for slot, key in enumerate(order):
        points = sorted(series[key])
        m = np.array([p[0] for p in points])
        label = (
            f"{key[0]} full kernel"
            if key[1] == "full"
            else f"{key[0]} k = {key[1]}, s = {key[2]}"
        )
        style = {
            "color": SERIES_COLORS[slot],
            "marker": SERIES_MARKERS[slot],
            "label": label,
        }
        query_axis.plot(m, [p[1] for p in points], **style)
        roc_axis.errorbar(
            m, [p[2] for p in points], yerr=[p[3] for p in points], capsize=2, **style
        )
    query_axis.set_xscale("log", base=2)
    query_axis.set_yscale("log")
    query_axis.set_xlabel("training-set size m")
    query_axis.set_ylabel("queries to stopping point (mean over seeds)")
    query_axis.set_title("Training cost")
    roc_axis.set_xscale("log", base=2)
    roc_axis.set_xlabel("training-set size m")
    roc_axis.set_ylabel("test ROC AUC (mean ± std)")
    roc_axis.set_title("Test ROC AUC at stopping point")
    query_axis.legend(loc="upper left")
    figure.suptitle(f"{name} ({validity_label(sweep_dir, status)})")
    figure.tight_layout()
    for path in save_figure(figure, sweep_dir, name, "scaling"):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
