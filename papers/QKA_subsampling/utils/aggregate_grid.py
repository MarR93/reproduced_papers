"""Aggregate a finished QKA grid sweep into the predeclared result table.

Implements the rules fixed in LOG.md "Phase 03 Experiment Runs / Sweep plan":

- per (ansatz, k, s) cell: completed vs expected runs, mean and std over seeds
  of test ROC AUC (``predict_proba``), weighted F1, accuracy and decision ROC
  AUC at the lowest-loss stopping point, queries to stop and speed-up;
- speed-up = mean full-kernel queries-to-stop / mean cell queries-to-stop
  (paper style), plus the median of the seed-paired ratios;
- paired difference against the full-kernel cell of the same ansatz and seed,
  with a 95% bootstrap CI that resamples seeds and, within each seed,
  class-stratified test points (same indices for both arms);
- equivalence verdict: ``equivalent`` when the ROC AUC CI lies in
  [-0.02, 0.02] and the F1 CI in [-0.05, 0.05]; otherwise
  ``not shown equivalent``;
- the controls B2 (untrained theta_init) and B4 (feature map only) are reported
  as extra rows per ansatz and compared against the full kernel the same way.

Needs ``utils/export_predictions.py`` output for the sweep. Writes
``results/<sweep_name>/grid_table.csv`` and ``grid_table.md`` and logs the
coverage check. The script fails if any planned run is missing, duplicated or
non-finite unless ``--allow-partial`` is passed, in which case the table is
labelled PARTIAL SWEEP.

Usage (from the repository root)::

    .venv/bin/python papers/QKA_subsampling/utils/aggregate_grid.py \
        papers/QKA_subsampling/outdir/sweep_<id>
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

PAPER_DIR = Path(__file__).resolve().parents[1]
ROC_MARGIN = 0.02
F1_MARGIN = 0.05
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 20261105

logger = logging.getLogger("aggregate_grid")


def _cell_key(training: dict) -> tuple:
    size = "full" if training["is_full_kernel"] else int(training["subkernel_size"])
    return size, int(training["num_subkernels"])


def load_sweep(sweep_dir: Path) -> tuple[dict, list[dict]]:
    """Return the sweep status and one record per completed run."""
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    prediction_dir = (
        PAPER_DIR / "outdir" / "analysis" / status["sweep_id"] / "predictions"
    )
    records = []
    for entry in status["runs"]:
        if entry["status"] != "COMPLETED":
            continue
        metrics = json.loads((sweep_dir / entry["metrics_path"]).read_text())
        predictions = np.load(prediction_dir / f"{entry['run_label']}.npz")
        training = metrics["training"]
        extra = {
            key: value
            for key, value in entry["candidate"].items()
            if key not in ("ansatz", "subkernel_size", "num_subkernels")
        }
        records.append(
            {
                "ansatz": metrics["kernel"]["ansatz"],
                "cell": _cell_key(training),
                "extra": json.dumps(extra, sort_keys=True),
                "num_train": int(training["num_train"]),
                "seed": int(metrics["seed"]),
                "training": training,
                "evaluation": metrics["evaluation"],
                "predictions": {key: predictions[key] for key in predictions.files},
            }
        )
    return status, records


def check_coverage(status: dict, records: list[dict]) -> list[str]:
    """Compare planned and observed runs; return the list of problems."""
    problems = []
    planned = {
        (json.dumps(e["candidate"], sort_keys=True), e["seed"]) for e in status["runs"]
    }
    if len(planned) != len(status["runs"]):
        problems.append("duplicate planned candidate x seed entries")
    missing = [e["run_label"] for e in status["runs"] if e["status"] != "COMPLETED"]
    if missing:
        problems.append(f"{len(missing)} planned runs not COMPLETED: {missing}")
    if len(status["runs"]) != status["expected_runs"]:
        problems.append("runs listed != expected_runs")
    seen = defaultdict(int)
    for record in records:
        seen[(record["ansatz"], record["cell"], record["extra"], record["seed"])] += 1
        values = [
            record["evaluation"]["trained_at_stop"][key]
            for key in ("roc_auc", "f1_weighted")
        ]
        if not all(math.isfinite(value) for value in values):
            problems.append(
                f"non-finite metric in {record['ansatz']} {record['cell']} seed {record['seed']}"
            )
    duplicates = [key for key, count in seen.items() if count > 1]
    if duplicates:
        problems.append(f"duplicate observed runs: {duplicates}")
    return problems


def stratified_resamples(
    labels: np.ndarray, count: int, rng: np.random.Generator
) -> np.ndarray:
    """``(count, n)`` index draws with replacement, class counts kept fixed."""
    blocks = []
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        blocks.append(members[rng.integers(0, members.size, (count, members.size))])
    return np.concatenate(blocks, axis=1)


def batched_roc_auc(labels: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """ROC AUC per row (Mann-Whitney with average ranks for ties).

    ``labels`` and ``scores`` are ``(B, n)``; the positive class is the larger
    label, as in ``lib.evaluation.kernel_svc_metrics``.
    """
    positive = labels == labels.max()
    num_positive = positive.sum(axis=1)
    num_negative = labels.shape[1] - num_positive
    ranks = rankdata(scores, method="average", axis=1)
    rank_sum = np.where(positive, ranks, 0.0).sum(axis=1)
    return (rank_sum - num_positive * (num_positive + 1) / 2) / (
        num_positive * num_negative
    )


def batched_weighted_f1(
    labels: np.ndarray, predicted: np.ndarray, classes: np.ndarray
) -> np.ndarray:
    """Support-weighted F1 per row (sklearn ``average="weighted"``, 0 if undefined)."""
    total = np.zeros(labels.shape[0])
    for label in classes:
        true_c, pred_c = labels == label, predicted == label
        true_positive = (true_c & pred_c).sum(axis=1)
        denominator = true_c.sum(axis=1) + pred_c.sum(axis=1)
        f1_c = np.divide(
            2 * true_positive,
            denominator,
            out=np.zeros(labels.shape[0]),
            where=denominator > 0,
        )
        total += f1_c * true_c.sum(axis=1)
    return total / labels.shape[1]


def _pair_deltas(arm, ref, arm_name, ref_name, indices):
    labels = arm["test_labels"][indices]
    classes = np.unique(arm["test_labels"])
    roc = batched_roc_auc(labels, arm[f"{arm_name}_proba"][indices]) - batched_roc_auc(
        labels, ref[f"{ref_name}_proba"][indices]
    )
    f1 = batched_weighted_f1(
        labels, arm[f"{arm_name}_predicted"][indices], classes
    ) - batched_weighted_f1(labels, ref[f"{ref_name}_predicted"][indices], classes)
    return roc, f1


def paired_bootstrap(
    pairs: list[tuple[dict, dict, str, str]], rng: np.random.Generator
) -> dict:
    """95% CI of the mean paired difference (arm - reference) over seeds x points.

    ``pairs`` holds per seed: (arm predictions, reference predictions, arm
    prefix, reference prefix). Each bootstrap sample draws seeds with
    replacement and, for every drawn slot, an independent class-stratified
    resample of that seed's test points, shared by both arms.
    """
    num_pairs = len(pairs)
    draws = BOOTSTRAP_SAMPLES * num_pairs
    roc_by_pair, f1_by_pair, observed = [], [], []
    for arm, ref, arm_name, ref_name in pairs:
        labels = arm["test_labels"]
        if not np.array_equal(labels, ref["test_labels"]):
            raise ValueError("paired runs have different test labels")
        roc, f1 = _pair_deltas(
            arm, ref, arm_name, ref_name, stratified_resamples(labels, draws, rng)
        )
        roc_by_pair.append(roc)
        f1_by_pair.append(f1)
        identity = np.arange(labels.size)[None, :]
        observed.append(_pair_deltas(arm, ref, arm_name, ref_name, identity))
    chosen = rng.integers(0, num_pairs, (BOOTSTRAP_SAMPLES, num_pairs))
    slots = np.arange(draws).reshape(BOOTSTRAP_SAMPLES, num_pairs)
    roc_samples = np.stack(roc_by_pair)[chosen, slots].mean(axis=1)
    f1_samples = np.stack(f1_by_pair)[chosen, slots].mean(axis=1)
    return {
        "delta_roc_auc": float(np.mean([value[0][0] for value in observed])),
        "delta_roc_auc_ci": [float(v) for v in np.percentile(roc_samples, [2.5, 97.5])],
        "delta_f1": float(np.mean([value[1][0] for value in observed])),
        "delta_f1_ci": [float(v) for v in np.percentile(f1_samples, [2.5, 97.5])],
    }


def direction(comparison: dict) -> str:
    """Sign of the ROC AUC difference: ``higher``/``lower`` when the CI excludes 0.

    Descriptive only; the predeclared equivalence verdict is ``verdict``.
    """
    low, high = comparison["delta_roc_auc_ci"]
    if low > 0:
        return "higher"
    if high < 0:
        return "lower"
    return "inconclusive"


def verdict(comparison: dict) -> str:
    roc_low, roc_high = comparison["delta_roc_auc_ci"]
    f1_low, f1_high = comparison["delta_f1_ci"]
    inside = (
        -ROC_MARGIN <= roc_low
        and roc_high <= ROC_MARGIN
        and -F1_MARGIN <= f1_low
        and f1_high <= F1_MARGIN
    )
    return "equivalent" if inside else "not shown equivalent"


def _mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=1)) if array.size > 1 else 0.0


def build_table(
    status: dict, records: list[dict], reference_records: list[dict] | None = None
) -> list[dict]:
    """One row per (extra, ansatz, cell) plus B2/B4 control rows.

    ``reference_records`` supplies the full-kernel runs when the sweep has no
    full-kernel cell of its own (paired by ansatz and seed).
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    expected = defaultdict(int)
    for entry in status["runs"]:
        candidate = entry["candidate"]
        size = candidate["subkernel_size"]
        extra = json.dumps(
            {
                k: v
                for k, v in candidate.items()
                if k not in ("ansatz", "subkernel_size", "num_subkernels")
            },
            sort_keys=True,
        )
        expected[
            (
                extra,
                candidate["ansatz"],
                (
                    size if size == "full" else int(size),
                    int(candidate["num_subkernels"]),
                ),
            )
        ] += 1
    groups = defaultdict(list)
    for record in records:
        groups[(record["extra"], record["ansatz"], record["cell"])].append(record)

    rows = []
    for key in sorted(
        expected,
        key=lambda k: (
            k[0],
            k[1],
            k[2][0] != "full",
            -(k[2][0] if k[2][0] != "full" else 0),
            k[2][1],
        ),
    ):
        extra, ansatz, cell = key
        runs = sorted(groups.get(key, []), key=lambda r: r["seed"])
        full_source = groups.get((extra, ansatz, ("full", 1)), []) or [
            r
            for r in reference_records or []
            if r["ansatz"] == ansatz and r["cell"] == ("full", 1)
        ]
        full_runs = {r["seed"]: r for r in full_source}
        row = {
            "group": extra,
            "ansatz": ansatz,
            "k": cell[0],
            "s": cell[1],
            "arm": "trained_at_stop",
            "completed_runs": len(runs),
            "expected_runs": expected[key],
            "status": "COMPLETE" if len(runs) == expected[key] else "PARTIAL",
        }
        if not runs:
            rows.append(row)
            continue
        row["m"] = runs[0]["num_train"]
        for metric in ("roc_auc", "f1_weighted", "accuracy", "roc_auc_decision"):
            row[f"{metric}_mean"], row[f"{metric}_std"] = _mean_std(
                [r["evaluation"]["trained_at_stop"][metric] for r in runs]
            )
        row["stop_iteration_mean"] = float(
            np.mean([r["training"]["stop_iteration"] for r in runs])
        )
        row["queries_to_stop_mean"] = float(
            np.mean([r["training"]["queries_offdiag_to_stop"] for r in runs])
        )
        row["queries_square_to_stop_mean"] = float(
            np.mean([r["training"]["queries_square_to_stop"] for r in runs])
        )
        paired = [r for r in runs if r["seed"] in full_runs]
        if cell != ("full", 1) and paired:
            full_mean = np.mean(
                [
                    full_runs[r["seed"]]["training"]["queries_offdiag_to_stop"]
                    for r in paired
                ]
            )
            row["speedup_mean_ratio"] = float(
                full_mean
                / np.mean([r["training"]["queries_offdiag_to_stop"] for r in paired])
            )
            row["speedup_median_paired"] = float(
                np.median(
                    [
                        full_runs[r["seed"]]["training"]["queries_offdiag_to_stop"]
                        / max(r["training"]["queries_offdiag_to_stop"], 1)
                        for r in paired
                    ]
                )
            )
            comparison = paired_bootstrap(
                [
                    (
                        r["predictions"],
                        full_runs[r["seed"]]["predictions"],
                        "trained_at_stop",
                        "trained_at_stop",
                    )
                    for r in paired
                ],
                rng,
            )
            row.update(
                comparison,
                paired_seeds=len(paired),
                verdict_vs_full=verdict(comparison),
                direction_roc_auc=direction(comparison),
            )
        rows.append(row)
        if cell == ("full", 1):
            for control in ("untrained", "feature_map_only"):
                if control not in runs[0]["evaluation"]:
                    continue
                control_row = {
                    key: row[key]
                    for key in (
                        "group",
                        "ansatz",
                        "k",
                        "s",
                        "completed_runs",
                        "expected_runs",
                        "status",
                        "m",
                    )
                }
                control_row["arm"] = control
                for metric in (
                    "roc_auc",
                    "f1_weighted",
                    "accuracy",
                    "roc_auc_decision",
                ):
                    control_row[f"{metric}_mean"], control_row[f"{metric}_std"] = (
                        _mean_std([r["evaluation"][control][metric] for r in runs])
                    )
                comparison = paired_bootstrap(
                    [
                        (r["predictions"], r["predictions"], control, "trained_at_stop")
                        for r in runs
                    ],
                    rng,
                )
                control_row.update(
                    comparison,
                    paired_seeds=len(runs),
                    verdict_vs_full=verdict(comparison),
                    direction_roc_auc=direction(comparison),
                )
                rows.append(control_row)
    return rows


COLUMNS = [
    "group",
    "ansatz",
    "k",
    "s",
    "arm",
    "m",
    "completed_runs",
    "expected_runs",
    "status",
    "roc_auc_mean",
    "roc_auc_std",
    "f1_weighted_mean",
    "f1_weighted_std",
    "accuracy_mean",
    "accuracy_std",
    "roc_auc_decision_mean",
    "roc_auc_decision_std",
    "stop_iteration_mean",
    "queries_to_stop_mean",
    "queries_square_to_stop_mean",
    "speedup_mean_ratio",
    "speedup_median_paired",
    "paired_seeds",
    "delta_roc_auc",
    "delta_roc_auc_ci",
    "delta_f1",
    "delta_f1_ci",
    "verdict_vs_full",
    "direction_roc_auc",
]


def _fmt(value) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, list):
        return "[" + ", ".join(f"{v:+.3f}" for v in value) + "]"
    if isinstance(value, float):
        return f"{value:.4g}" if abs(value) >= 1000 else f"{value:.3f}"
    return str(value)


def write_outputs(rows: list[dict], output_dir: Path, header: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "grid_table.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value) if isinstance(value, list) else value
                    for key, value in row.items()
                }
            )
    shown = [
        "ansatz",
        "k",
        "s",
        "arm",
        "completed_runs",
        "roc_auc_mean",
        "roc_auc_std",
        "f1_weighted_mean",
        "f1_weighted_std",
        "queries_to_stop_mean",
        "speedup_mean_ratio",
        "delta_roc_auc_ci",
        "delta_f1_ci",
        "verdict_vs_full",
        "direction_roc_auc",
    ]
    lines = [header, "", "| " + " | ".join(shown) + " |", "|" + "---|" * len(shown)]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(key)) for key in shown) + " |")
    (output_dir / "grid_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument(
        "--reference-sweep",
        type=Path,
        default=None,
        help="Sweep whose full-kernel runs are the paired reference (same code, data, seeds)",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    sweep_dir = args.sweep_dir.resolve()
    status, records = load_sweep(sweep_dir)
    problems = check_coverage(status, records)
    label = (
        "COMPLETE SWEEP"
        if not problems and status["status"] == "COMPLETED"
        else "PARTIAL SWEEP"
    )
    for problem in problems:
        logger.warning("COVERAGE_PROBLEM | %s", problem)
    if problems and not args.allow_partial:
        raise SystemExit(f"{label}: {problems}")
    reference_records = None
    reference_note = ""
    if args.reference_sweep is not None:
        reference_status, reference_records = load_sweep(args.reference_sweep.resolve())
        if reference_status["code"].get("paper_code_sha256") != status["code"].get(
            "paper_code_sha256"
        ):
            raise SystemExit(
                "reference sweep was run with a different code fingerprint"
            )
        reference_note = (
            f" Full-kernel reference runs from sweep `{reference_status['sweep_id']}`."
        )
    rows = build_table(status, records, reference_records)
    name = status["spec"]["name"]
    header = (
        f"# {name}: {label}\n\nSweep `{status['sweep_id']}`, {len(records)}/{status['expected_runs']} runs, "
        f"code {status['code'].get('commit', '')[:7]} / {status['code'].get('paper_code_sha256', '')[:12]}. "
        f"Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). "
        f"Delta CIs: paired bootstrap ({BOOTSTRAP_SAMPLES} samples, seeds x stratified test points) vs full kernel of the same "
        f"ansatz and seed; equivalent = ROC CI in +-{ROC_MARGIN} and F1 CI in +-{F1_MARGIN}."
        f"{reference_note}"
    )
    output_dir = PAPER_DIR / "results" / name
    write_outputs(rows, output_dir, header)
    logger.info(
        "AGGREGATE_WRITTEN | label=%s | rows=%d | path=%s",
        label,
        len(rows),
        output_dir / "grid_table.csv",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
