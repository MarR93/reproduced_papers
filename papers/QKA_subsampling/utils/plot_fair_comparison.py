"""Phase 5 figure: test ROC AUC against training queries to stop, per dataset.

One panel per dataset (ZZ, Coset, PCam AF vs D, PCam NBU vs AFD). Points are
locally executed cell means over seeds from ``results/<grid>/grid_table.csv``
for every grid listed in ``utils/fair_comparison.py`` (all optimisers pooled):

- gate sub-kernel QKA cells and gate full-kernel QKA (B1, mean ± std);
- MerLin (simulation) sub-kernel cells and full kernel;
- horizontal references with 0 training queries: classical kernel SVC (B5),
  untrained gate kernel (B2) and untrained MerLin kernel.

Paper-reported values are not drawn: their query convention is undefined and
the PCam panels use substitute data (see ``results/fair_comparison.md``).

Writes ``results/fair_comparison.png``.

Usage (from the repository root)::

    .venv/bin/python papers/QKA_subsampling/utils/plot_fair_comparison.py
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
from fair_comparison import CLASSICAL, GRIDS, RESULTS_DIR, coverage_and_timing, read_csv  # noqa: E402
from plot_style import SERIES_COLORS, SERIES_MARKERS, TEXT_COLOR, apply_style  # noqa: E402

PANELS = (
    ("zz", "ZZ ad hoc (paper data, 5 seeds)"),
    ("coset", "Coset LCE (paper data, 5 seeds)"),
    ("pcam_af_vs_d", "PCam AF vs D (substitute-data)"),
    ("pcam_nbu_vs_afd", "PCam NBU vs AFD (substitute-data)"),
)
SERIES = {
    ("gate", "sub"): ("Gate sub-kernel QKA (cell means)", 0),
    ("gate", "full"): ("Gate full-kernel QKA, B1 (mean ± std)", 1),
    ("merlin", "sub"): ("MerLin sub-kernel (simulation)", 2),
    ("merlin", "full"): ("MerLin full kernel (simulation)", 3),
}


def collect(dataset: str) -> dict:
    points = {key: [] for key in SERIES}
    untrained = {"gate": [], "merlin": []}
    for name, grid_dataset, _, family in GRIDS:
        if grid_dataset != dataset:
            continue
        for row in read_csv(RESULTS_DIR / name / "grid_table.csv"):
            if row["arm"] == "untrained":
                untrained[family].append(float(row["roc_auc_mean"]))
            if row["arm"] != "trained_at_stop":
                continue
            kind = "full" if row["k"] == "full" else "sub"
            points[(family, kind)].append(
                (
                    float(row["queries_to_stop_mean"]),
                    float(row["roc_auc_mean"]),
                    float(row["roc_auc_std"]),
                )
            )
    classical_dir = coverage_and_timing(CLASSICAL[dataset])["directory"]
    classical = [
        float(r["roc_auc"])
        for r in read_csv(classical_dir / "summary.csv")
        if r["status"] == "COMPLETED"
    ]
    return {"points": points, "untrained": untrained, "classical": classical}


def main() -> int:
    apply_style()
    figure, axes = plt.subplots(2, 2, figsize=(11, 8.2))
    for axis, (dataset, title) in zip(axes.flat, PANELS, strict=True):
        data = collect(dataset)
        for key, (label, slot) in SERIES.items():
            values = data["points"][key]
            if not values:
                continue
            queries, roc, std = zip(*values, strict=True)
            if key[1] == "full":
                axis.errorbar(
                    queries,
                    roc,
                    yerr=std,
                    fmt=SERIES_MARKERS[slot],
                    color=SERIES_COLORS[slot],
                    markersize=8,
                    capsize=3,
                    linewidth=1.2,
                    markeredgecolor="white",
                    label=label,
                    zorder=3,
                )
            else:
                axis.scatter(
                    queries,
                    roc,
                    marker=SERIES_MARKERS[slot],
                    color=SERIES_COLORS[slot],
                    s=26,
                    alpha=0.75,
                    edgecolors="white",
                    linewidths=0.6,
                    label=label,
                    zorder=2,
                )
        references = (
            (
                statistics.mean(data["classical"]),
                "--",
                SERIES_COLORS[4],
                "B5 classical SVC",
            ),
            (
                statistics.mean(data["untrained"]["gate"]),
                ":",
                TEXT_COLOR,
                "B2 untrained (gate)",
            ),
            (
                statistics.mean(data["untrained"]["merlin"]),
                "-.",
                "#8a8985",
                "B2 untrained (MerLin)",
            ),
        )
        for value, style, color, label in references:
            axis.axhline(
                value,
                linestyle=style,
                color=color,
                linewidth=1.4,
                label=label,
                zorder=1,
            )
        axis.set_xscale("log")
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("Training queries to stop (s·k(k−1)/2 per evaluation)")
        axis.set_ylabel("Test ROC AUC")
        axis.set_ylim(0.3, 1.03)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5)
    figure.suptitle(
        "Fair comparison: accuracy vs training cost (all optimisers pooled; local runs only; "
        "MerLin = adaptation, simulation)",
        fontsize=11,
    )
    figure.tight_layout(rect=(0, 0.07, 1, 0.96))
    out = RESULTS_DIR / "fair_comparison.png"
    figure.savefig(out, dpi=150)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
