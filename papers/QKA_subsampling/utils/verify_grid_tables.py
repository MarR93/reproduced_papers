"""Independent recalculation of the grid tables (Phase 3 audit item P3-09).

``utils/aggregate_grid.py`` builds ``results/<sweep>/grid_table.csv``. This
script recomputes the same quantities through a separate code path and compares
them:

1. Coverage: the planned (candidate, seed) set in ``sweep_status.json`` equals
   the set of runs whose ``metrics.json`` exists, has a COMPLETED
   ``run_status.json`` and finite test metrics.
2. Per-cell means and standard deviations (ddof 1) of test ROC AUC and weighted
   F1, read from each run's ``metrics.json`` (not from ``summary.csv``),
   must match ``grid_table.csv`` to 1e-9.
3. Observed paired differences to the full kernel (same ansatz and seed), with
   ROC AUC and F1 recomputed by scikit-learn from the exported test predictions
   (``outdir/analysis/<sweep_id>/predictions``), must match to 1e-9.
4. Equivalence verdicts: an independent percentile bootstrap (its own RNG seed,
   a Python loop over samples, pairwise-comparison ROC AUC instead of ranks)
   with the predeclared margins (±0.02 ROC AUC, ±0.05 F1). Bootstrap CIs differ
   from the published ones by Monte Carlo error, so a verdict mismatch is
   reported as ``boundary`` when a published CI endpoint lies within
   ``--boundary`` of a margin, and as ``MISMATCH`` otherwise.

Exit code 1 if any coverage, mean/std, observed-difference check or
non-boundary verdict fails. Writes ``results/grid_verification.md``.

Usage (from the repository root)::

    .venv/bin/python papers/QKA_subsampling/utils/verify_grid_tables.py \
        papers/QKA_subsampling/outdir/sweep_<id> [...] --workers 8
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

PAPER_DIR = Path(__file__).resolve().parents[1]
ROC_MARGIN = 0.02
F1_MARGIN = 0.05
TOLERANCE = 1e-9
VERIFY_SEED = 7_654_321


def pairwise_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positive = scores[labels == labels.max()]
    negative = scores[labels != labels.max()]
    greater = (positive[:, None] > negative[None, :]).sum()
    ties = (positive[:, None] == negative[None, :]).sum()
    return (greater + 0.5 * ties) / (positive.size * negative.size)


def weighted_f1(labels: np.ndarray, predicted: np.ndarray) -> float:
    total = 0.0
    for label in np.unique(labels):
        true_c, pred_c = labels == label, predicted == label
        denominator = true_c.sum() + pred_c.sum()
        if denominator:
            total += 2 * (true_c & pred_c).sum() / denominator * true_c.sum()
    return total / labels.size


def bootstrap_ci(pairs, samples: int, rng: np.random.Generator):
    """Percentile CI of the mean paired (arm - reference) difference."""
    roc_means, f1_means = [], []
    for _ in range(samples):
        roc_diffs, f1_diffs = [], []
        for slot in rng.integers(0, len(pairs), len(pairs)):
            labels, arm_proba, arm_pred, ref_proba, ref_pred = pairs[slot]
            index = np.concatenate(
                [
                    rng.choice(np.flatnonzero(labels == c), (labels == c).sum())
                    for c in np.unique(labels)
                ]
            )
            y = labels[index]
            roc_diffs.append(
                pairwise_auc(y, arm_proba[index]) - pairwise_auc(y, ref_proba[index])
            )
            f1_diffs.append(
                weighted_f1(y, arm_pred[index]) - weighted_f1(y, ref_pred[index])
            )
        roc_means.append(np.mean(roc_diffs))
        f1_means.append(np.mean(f1_diffs))
    return np.percentile(roc_means, [2.5, 97.5]), np.percentile(f1_means, [2.5, 97.5])


def load_runs(sweep_dir: Path):
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    prediction_dir = (
        PAPER_DIR / "outdir" / "analysis" / status["sweep_id"] / "predictions"
    )
    problems, runs = [], {}
    planned = set()
    for entry in status["runs"]:
        candidate = entry["candidate"]
        key = (
            candidate["ansatz"],
            str(candidate["subkernel_size"]),
            int(candidate["num_subkernels"]),
            int(entry["seed"]),
        )
        if key in planned:
            problems.append(f"duplicate planned run {key}")
        planned.add(key)
        run_dir = (
            (sweep_dir / entry["metrics_path"]).parent
            if entry.get("metrics_path")
            else None
        )
        if run_dir is None or not (run_dir / "metrics.json").exists():
            problems.append(f"missing metrics for {key}")
            continue
        run_status = json.loads((run_dir / "run_status.json").read_text())
        if run_status["status"] != "COMPLETED":
            problems.append(f"run status {run_status['status']} for {key}")
            continue
        metrics = json.loads((run_dir / "metrics.json").read_text())
        evaluation = metrics["evaluation"]
        if not all(
            math.isfinite(evaluation["trained_at_stop"][m])
            for m in ("roc_auc", "f1_weighted")
        ):
            problems.append(f"non-finite metric for {key}")
        if int(metrics["seed"]) != key[3] or metrics["kernel"]["ansatz"] != key[0]:
            problems.append(f"metrics.json identity differs from the plan for {key}")
        runs[key] = {
            "evaluation": evaluation,
            "predictions": dict(np.load(prediction_dir / f"{entry['run_label']}.npz")),
        }
    if len(runs) != status["expected_runs"]:
        problems.append(f"{len(runs)} valid runs, {status['expected_runs']} expected")
    return status["spec"]["name"], runs, problems


def published_rows(name: str) -> dict:
    with (PAPER_DIR / "results" / name / "grid_table.csv").open() as handle:
        return {
            (r["ansatz"], r["k"], int(r["s"]), r["arm"]): r
            for r in csv.DictReader(handle)
        }


def parse_interval(text: str) -> list[float]:
    return [float(v) for v in text.strip("[]").split(",")]


def verify_sweep(args: tuple[Path, int, float]) -> dict:
    sweep_dir, samples, boundary = args
    name, runs, problems = load_runs(sweep_dir)
    published = published_rows(name)
    rng = np.random.default_rng(VERIFY_SEED)
    cells = defaultdict(dict)
    for (ansatz, size, s, seed), run in runs.items():
        cells[(ansatz, size, s)][seed] = run
    full_sizes = {size for (_, size, _) in cells if size == "full"}
    if not full_sizes:
        problems.append("no full-kernel cell in this sweep; verdicts not checked")
    checked_values = 0
    verdict_rows = []
    for (ansatz, size, s), by_seed in sorted(cells.items()):
        seeds = sorted(by_seed)
        arms = ["trained_at_stop"]
        if size == "full":
            arms += [
                a
                for a in ("untrained", "feature_map_only")
                if a in by_seed[seeds[0]]["evaluation"]
            ]
        for arm in arms:
            row = published.get((ansatz, size, s, arm))
            if row is None:
                problems.append(f"no published row for {ansatz} {size} {s} {arm}")
                continue
            for metric in ("roc_auc", "f1_weighted"):
                values = [by_seed[seed]["evaluation"][arm][metric] for seed in seeds]
                mean, std = statistics.mean(values), statistics.stdev(values)
                for label, ours in (("mean", mean), ("std", std)):
                    if abs(ours - float(row[f"{metric}_{label}"])) > TOLERANCE:
                        problems.append(
                            f"{ansatz} {size} {s} {arm} {metric}_{label} differs"
                        )
                    checked_values += 1
            if size == "full" and arm == "trained_at_stop" or not full_sizes:
                continue
            reference = cells[(ansatz, "full", 1)] if size != "full" else by_seed
            pairs, observed_roc, observed_f1 = [], [], []
            for seed in seeds:
                arm_p = by_seed[seed]["predictions"]
                ref_p = reference[seed]["predictions"]
                labels = arm_p["test_labels"]
                pairs.append(
                    (
                        labels,
                        arm_p[f"{arm}_proba"],
                        arm_p[f"{arm}_predicted"],
                        ref_p["trained_at_stop_proba"],
                        ref_p["trained_at_stop_predicted"],
                    )
                )
                observed_roc.append(
                    roc_auc_score(labels, arm_p[f"{arm}_proba"])
                    - roc_auc_score(labels, ref_p["trained_at_stop_proba"])
                )
                observed_f1.append(
                    f1_score(labels, arm_p[f"{arm}_predicted"], average="weighted")
                    - f1_score(
                        labels, ref_p["trained_at_stop_predicted"], average="weighted"
                    )
                )
            for label, ours in (
                ("delta_roc_auc", np.mean(observed_roc)),
                ("delta_f1", np.mean(observed_f1)),
            ):
                if abs(ours - float(row[label])) > TOLERANCE:
                    problems.append(f"{ansatz} {size} {s} {arm} {label} differs")
                checked_values += 1
            roc_ci, f1_ci = bootstrap_ci(pairs, samples, rng)
            ours_verdict = (
                "equivalent"
                if -ROC_MARGIN <= roc_ci[0]
                and roc_ci[1] <= ROC_MARGIN
                and -F1_MARGIN <= f1_ci[0]
                and f1_ci[1] <= F1_MARGIN
                else "not shown equivalent"
            )
            pub_roc, pub_f1 = (
                parse_interval(row["delta_roc_auc_ci"]),
                parse_interval(row["delta_f1_ci"]),
            )
            distance = min(
                abs(abs(pub_roc[0]) - ROC_MARGIN),
                abs(abs(pub_roc[1]) - ROC_MARGIN),
                abs(abs(pub_f1[0]) - F1_MARGIN),
                abs(abs(pub_f1[1]) - F1_MARGIN),
            )
            if ours_verdict == row["verdict_vs_full"]:
                outcome = "match"
            elif distance <= boundary:
                outcome = "boundary"
            else:
                outcome = "MISMATCH"
                problems.append(
                    f"{ansatz} {size} {s} {arm} verdict {ours_verdict} vs {row['verdict_vs_full']}"
                )
            verdict_rows.append(
                {
                    "cell": f"{ansatz} k={size} s={s} {arm}",
                    "published": row["verdict_vs_full"],
                    "independent": ours_verdict,
                    "outcome": outcome,
                    "max_ci_endpoint_shift": float(
                        max(
                            np.abs(roc_ci - pub_roc).max(), np.abs(f1_ci - pub_f1).max()
                        )
                    ),
                }
            )
    return {
        "sweep": name,
        "runs": len(runs),
        "values_checked": checked_values,
        "verdicts": verdict_rows,
        "problems": problems,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep_dirs", type=Path, nargs="+")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--boundary", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    jobs = [(d.resolve(), args.samples, args.boundary) for d in args.sweep_dirs]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        reports = list(pool.map(verify_sweep, jobs))
    lines = [
        "# Independent grid-table verification (P3-09)",
        "",
        f"Bootstrap: {args.samples} samples, RNG seed {VERIFY_SEED}; boundary tolerance"
        f" {args.boundary}. Means/stds and observed differences compared at {TOLERANCE}.",
        "",
        "| sweep | runs | values matched | verdicts match / boundary / mismatch | max CI endpoint shift | problems |",
        "|---|---:|---:|---|---:|---|",
    ]
    failed = False
    for report in reports:
        outcomes = [v["outcome"] for v in report["verdicts"]]
        shift = max(
            (v["max_ci_endpoint_shift"] for v in report["verdicts"]), default=0.0
        )
        failed |= bool(report["problems"])
        lines.append(
            f"| {report['sweep']} | {report['runs']} | {report['values_checked']} | "
            f"{outcomes.count('match')} / {outcomes.count('boundary')} / {outcomes.count('MISMATCH')} | "
            f"{shift:.4f} | {'; '.join(report['problems']) or 'none'} |"
        )
    boundary_rows = [
        (report["sweep"], v)
        for report in reports
        for v in report["verdicts"]
        if v["outcome"] != "match"
    ]
    if boundary_rows:
        lines += ["", "Verdicts that differ (published vs independent):", ""]
        lines += [
            f"- {sweep}: {v['cell']}: {v['published']} vs {v['independent']} ({v['outcome']})"
            for sweep, v in boundary_rows
        ]
    lines.append("")
    lines.append(f"Overall: {'FAIL' if failed else 'PASS'}")
    (PAPER_DIR / "results" / "grid_verification.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
