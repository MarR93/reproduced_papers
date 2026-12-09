"""Query-matched full-kernel control (B3) as a table.

For every sub-kernel run of a ZZ/Coset grid sweep, the matched control is the
full-kernel run of the same ansatz and seed evaluated at the last test
checkpoint (``trajectory_eval.csv``) whose cumulative off-diagonal training
queries do not exceed the sub-kernel run's queries to its stopping point. When
no checkpoint fits the budget, the control is the full kernel at θ_init (the
run's ``untrained_roc_auc``), since the full kernel cannot complete the first
checkpoint interval within that budget. The control therefore never receives
more queries than the sub-kernel run; checkpoints are every
``evaluation.trajectory_eval_every`` iterations, so it can receive fewer.

Writes ``results/<sweep_name>/query_matched_control.csv`` (one row per cell:
mean ROC AUC of the sub-kernel run and of the matched control, mean paired
difference, and how many seeds the sub-kernel run is ahead / tied / behind)
and prints a per-sweep summary.

Usage (from the repository root)::

    .venv/bin/python papers/QKA_subsampling/utils/query_matched_control.py \
        papers/QKA_subsampling/outdir/sweep_<id> [...]
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_style import PAPER_DIR, load_sweep_status  # noqa: E402


def read_csv(path: Path) -> list[dict]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def matched_full_kernel_roc(trajectory: list[dict], untrained: float, budget: float):
    affordable = [
        float(row["roc_auc"])
        for row in trajectory
        if float(row["cumulative_queries_offdiag"]) <= budget
    ]
    return affordable[-1] if affordable else untrained


def summarize_sweep(sweep_dir: Path) -> tuple[str, list[dict]]:
    status = load_sweep_status(sweep_dir)
    name = status["spec"]["name"]
    runs = [
        r for r in read_csv(sweep_dir / "summary.csv") if r["status"] == "COMPLETED"
    ]
    num_train = {int(r["num_train"]) for r in runs}.pop()
    full_runs = {
        (r["ansatz"], r["seed"]): r
        for r in runs
        if int(r["subkernel_size"]) == num_train
    }
    cells = defaultdict(list)
    for run in runs:
        if int(run["subkernel_size"]) == num_train:
            continue
        full = full_runs[(run["ansatz"], run["seed"])]
        trajectory = read_csv(sweep_dir / full["run_dir"] / "trajectory_eval.csv")
        control = matched_full_kernel_roc(
            trajectory,
            float(full["untrained_roc_auc"]),
            float(run["queries_offdiag_to_stop"]),
        )
        cells[
            (run["ansatz"], int(run["subkernel_size"]), int(run["num_subkernels"]))
        ].append((float(run["roc_auc"]), control))
    rows = []
    for (ansatz, k, s), pairs in sorted(
        cells.items(), key=lambda kv: (kv[0][0], -kv[0][1], kv[0][2])
    ):
        differences = [sub - control for sub, control in pairs]
        rows.append(
            {
                "ansatz": ansatz,
                "k": k,
                "s": s,
                "seeds": len(pairs),
                "sub_kernel_roc_auc_mean": round(
                    statistics.mean(p[0] for p in pairs), 4
                ),
                "query_matched_full_roc_auc_mean": round(
                    statistics.mean(p[1] for p in pairs), 4
                ),
                "paired_difference_mean": round(statistics.mean(differences), 4),
                "seeds_sub_ahead": sum(d > 0 for d in differences),
                "seeds_tied": sum(d == 0 for d in differences),
                "seeds_sub_behind": sum(d < 0 for d in differences),
            }
        )
    out_path = PAPER_DIR / "results" / name / "query_matched_control.csv"
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return name, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep_dirs", type=Path, nargs="+")
    args = parser.parse_args()
    for sweep_dir in args.sweep_dirs:
        name, rows = summarize_sweep(sweep_dir.resolve())
        ahead = sum(r["paired_difference_mean"] > 0 for r in rows)
        behind = sum(r["paired_difference_mean"] < 0 for r in rows)
        print(
            f"{name}: sub-kernel ahead of the query-matched full kernel in {ahead}/"
            f"{len(rows)} cells (mean over seeds), behind in {behind}; median paired"
            f" difference {statistics.median(r['paired_difference_mean'] for r in rows):+.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
