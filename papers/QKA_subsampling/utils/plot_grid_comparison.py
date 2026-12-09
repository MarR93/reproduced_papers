"""Fig. 2 analogue: test ROC AUC and query speed-up per (k, s) cell, paper vs reproduction.

Reads ``results/<sweep_name>/paper_comparison.csv`` (``utils/compare_with_paper.py``)
for the sweep passed on the command line; writes ``grid_comparison.png`` to the
sweep's ``figures/`` folder and to ``results/<sweep_name>/``.

Usage (from the repository root)::

    .venv/bin/python papers/QKA_subsampling/utils/plot_grid_comparison.py \
        papers/QKA_subsampling/outdir/sweep_<id>
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from plot_style import (  # noqa: E402
    PAPER_DIR,
    SERIES_COLORS,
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
    with (PAPER_DIR / "results" / name / "paper_comparison.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    apply_style()
    ansatze = sorted({row["ansatz"] for row in rows})
    figure, axes = plt.subplots(
        2, len(ansatze), figsize=(5.2 * len(ansatze), 6.2), sharey="row", squeeze=False
    )
    for column, ansatz in enumerate(ansatze):
        cells = [row for row in rows if row["ansatz"] == ansatz]
        labels = ["full" if r["k"] == "full" else f"{r['k']}/{r['s']}" for r in cells]
        x = np.arange(len(cells))
        roc_axis, speed_axis = axes[0, column], axes[1, column]
        roc_axis.errorbar(
            x,
            [float(r["roc_auc_mean"]) for r in cells],
            yerr=[float(r["roc_auc_std"]) for r in cells],
            fmt="o",
            color=SERIES_COLORS[0],
            capsize=2,
            label="reproduced (mean ± std)",
        )
        paper_roc = [
            float(r["paper_roc_auc"]) if r.get("paper_roc_auc") else np.nan
            for r in cells
        ]
        roc_axis.plot(
            x,
            paper_roc,
            "s",
            mfc="none",
            mec=SERIES_COLORS[1],
            mew=1.6,
            label="paper (single value)",
        )
        roc_axis.set_title(f"{ansatz}: test ROC AUC at stopping point")
        roc_axis.set_ylim(min(0.5, np.nanmin(paper_roc) - 0.05), 1.03)
        speed_axis.plot(
            x,
            [float(r["speedup"]) for r in cells],
            "o",
            color=SERIES_COLORS[0],
            label="reproduced",
        )
        speed_axis.plot(
            x,
            [
                float(r["paper_speedup"]) if r.get("paper_speedup") else np.nan
                for r in cells
            ],
            "s",
            mfc="none",
            mec=SERIES_COLORS[1],
            mew=1.6,
            label="paper",
        )
        speed_axis.axhline(1.0, color="#8c8b84", linewidth=1)
        speed_axis.set_yscale("log")
        speed_axis.set_title(f"{ansatz}: query speed-up vs full kernel")
        for axis in (roc_axis, speed_axis):
            axis.set_xticks(x, labels, rotation=60)
            axis.set_xlabel("k / s")
        roc_axis.set_ylabel("ROC AUC")
        speed_axis.set_ylabel("full queries / cell queries (to stop)")
    axes[0, 0].legend(loc="lower left")
    axes[1, 0].legend(loc="upper left")
    figure.suptitle(f"{name} ({validity_label(sweep_dir, status)})")
    figure.tight_layout()
    for path in save_figure(figure, sweep_dir, name, "grid_comparison"):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
