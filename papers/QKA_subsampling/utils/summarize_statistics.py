"""Cross-sweep statistics summary for the Phase 3 report and the README.

Reads, for every grid sweep (E1-E8), ``results/<sweep_name>/grid_table.csv``
(``utils/aggregate_grid.py``) and ``results/<sweep_name>/paper_comparison.csv``
(``utils/compare_with_paper.py``), plus the classical B5 baseline sweeps'
``summary.csv``. Writes one row per (sweep, ansatz) with:

- full-kernel test ROC AUC (mean +/- std over seeds) and the paper value;
- the range of sub-kernel cell means and of the paper's sub-kernel values;
- how many sub-kernel cells are ``equivalent`` to the full kernel under the
  predeclared rule (paired 95 % bootstrap CI inside +/-0.02 ROC AUC and
  +/-0.05 F1), ``not shown equivalent``, and, among the latter, how many have
  a ROC AUC difference CI entirely below zero (``lower``);
- post hoc (not part of the predeclared rule): how many cells are
  non-inferior in ROC AUC, i.e. the lower bound of the paired CI is >= -0.02,
  which separates cells that only cross the upper margin (sub-kernel higher
  than the full kernel) from cells that may be worse;
- the untrained-kernel (B2) and feature-map-only (B4) controls and the tuned
  classical kernel SVC (B5) on the same splits;
- the range of per-cell paired median speed-ups (s * k(k-1)/2 convention) and
  of the paper's speed-ups.

Writes ``results/statistics_summary.csv`` and ``results/statistics_summary.md``.

Usage (from the repository root)::

    .venv/bin/python papers/QKA_subsampling/utils/summarize_statistics.py \
        --grid-sweeps outdir/sweep_e1_... [...] --classical-sweeps outdir/sweep_b5_... [...]
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_with_paper import _sweep_key  # noqa: E402
from plot_style import PAPER_DIR, load_sweep_status, validity_label  # noqa: E402

RESULTS_DIR = PAPER_DIR / "results"
NONINFERIORITY_MARGIN = 0.02
CLASSICAL_DATASET = {
    "b5_zz_classical": "zz",
    "b5_coset_classical": "coset",
    "b5_bracs_af_vs_d_pcam_classical": "bracs_af_vs_d",
    "b5_bracs_nbu_vs_afd_pcam_classical": "bracs_nbu_vs_afd",
}


def ci_lower_bound(interval: str) -> float:
    return float(interval.strip("[]").split(",")[0])


def read_csv(path: Path) -> list[dict]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def mean_std(values: list[float]) -> str:
    return f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}"


def value_range(values: list[float], digits: int = 3) -> str:
    return f"{min(values):.{digits}f}–{max(values):.{digits}f}"


def classical_baselines(sweep_dirs: list[Path]) -> dict[str, str]:
    baselines = {}
    for sweep_dir in sweep_dirs:
        name = load_sweep_status(sweep_dir)["spec"]["name"]
        runs = [
            r for r in read_csv(sweep_dir / "summary.csv") if r["status"] == "COMPLETED"
        ]
        roc = [float(r["roc_auc"]) for r in runs]
        f1 = [float(r["f1_weighted"]) for r in runs]
        baselines[CLASSICAL_DATASET[name]] = (
            f"{mean_std(roc)} (F1 {statistics.mean(f1):.3f}; {len(runs)} seeds)"
        )
    return baselines


def summarize_sweep(sweep_dir: Path, classical: dict[str, str]) -> list[dict]:
    status = load_sweep_status(sweep_dir)
    name = status["spec"]["name"]
    dataset, optimizer = _sweep_key(name)
    grid = read_csv(RESULTS_DIR / name / "grid_table.csv")
    paper = read_csv(RESULTS_DIR / name / "paper_comparison.csv")
    rows = []
    for ansatz in sorted({r["ansatz"] for r in grid}):
        cells = [r for r in grid if r["ansatz"] == ansatz]
        full = next(
            r for r in cells if r["k"] == "full" and r["arm"] == "trained_at_stop"
        )
        untrained = next(r for r in cells if r["arm"] == "untrained")
        feature_map = next(r for r in cells if r["arm"] == "feature_map_only")
        subs = [r for r in cells if r["k"] != "full" and r["arm"] == "trained_at_stop"]
        paper_rows = [r for r in paper if r["ansatz"] == ansatz]
        paper_full = next(r for r in paper_rows if r["k"] == "full")
        paper_subs = [r for r in paper_rows if r["k"] != "full"]
        verdicts = [r["verdict_vs_full"] for r in subs]
        rows.append(
            {
                "sweep": name,
                "dataset": dataset,
                "optimizer": optimizer,
                "label": validity_label(sweep_dir, status),
                "ansatz": ansatz,
                "full_roc_auc": f"{float(full['roc_auc_mean']):.3f} ± "
                f"{float(full['roc_auc_std']):.3f}",
                "paper_full_roc_auc": paper_full["paper_roc_auc"],
                "sub_roc_auc_cell_means": value_range(
                    [float(r["roc_auc_mean"]) for r in subs]
                ),
                "paper_sub_roc_auc": value_range(
                    [float(r["paper_roc_auc"]) for r in paper_subs]
                ),
                "cells": len(subs),
                "equivalent": verdicts.count("equivalent"),
                "not_shown_equivalent": verdicts.count("not shown equivalent"),
                "lower_ci_below_zero": sum(
                    r["direction_roc_auc"] == "lower" for r in subs
                ),
                "noninferior_roc_post_hoc": sum(
                    ci_lower_bound(r["delta_roc_auc_ci"]) >= -NONINFERIORITY_MARGIN
                    for r in subs
                ),
                "untrained_roc_auc": f"{float(untrained['roc_auc_mean']):.3f}",
                "feature_map_only_roc_auc": f"{float(feature_map['roc_auc_mean']):.3f}",
                "classical_b5_roc_auc": classical[dataset],
                "speedup_paired_median": value_range(
                    [float(r["speedup_median_paired"]) for r in subs], 1
                ),
                "paper_speedup": value_range(
                    [float(r["paper_speedup"]) for r in paper_subs], 1
                ),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--grid-sweeps", type=Path, nargs="+", required=True)
    parser.add_argument("--classical-sweeps", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    classical = classical_baselines([p.resolve() for p in args.classical_sweeps])
    rows = [
        row
        for sweep_dir in args.grid_sweeps
        for row in summarize_sweep(sweep_dir.resolve(), classical)
    ]
    with (RESULTS_DIR / "statistics_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Statistics summary (test ROC AUC, mean ± std over seeds)",
        "",
        "Equivalence: paired 95 % bootstrap CI of the difference to the full kernel"
        " inside ±0.02 ROC AUC and ±0.05 F1. 'lower' = ROC AUC difference CI entirely"
        " below zero. 'non-inf.' (post hoc, not the predeclared rule): ROC AUC"
        " difference CI lower bound ≥ −0.02. Speed-up: per-cell paired median,"
        " s·k(k−1)/2 queries per evaluation to the lowest-loss stop.",
        "",
        "| sweep | label | ansatz | full (ours) | full (paper) | sub cells (ours) |"
        " sub (paper) | equiv / not shown / lower | non-inf. | untrained |"
        " feature map only | classical B5 | speed-up (ours) | speed-up (paper) |",
        "|---|---|---|---|---:|---|---|---|---|---:|---:|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['sweep']} | {r['label']} | {r['ansatz']} | {r['full_roc_auc']} | "
            f"{r['paper_full_roc_auc']} | {r['sub_roc_auc_cell_means']} | "
            f"{r['paper_sub_roc_auc']} | {r['equivalent']} / "
            f"{r['not_shown_equivalent']} / {r['lower_ci_below_zero']} (of {r['cells']}) | "
            f"{r['noninferior_roc_post_hoc']} | "
            f"{r['untrained_roc_auc']} | {r['feature_map_only_roc_auc']} | "
            f"{r['classical_b5_roc_auc']} | {r['speedup_paired_median']} | "
            f"{r['paper_speedup']} |"
        )
    (RESULTS_DIR / "statistics_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
