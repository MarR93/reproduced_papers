"""Phase 5 comparison table: QCNN vs classical baseline (and MerLin) per (n, N).

Reads ``metrics.json`` and ``run_status.json`` of every completed run listed
in the given sweeps' ``sweep_status.json`` and applies the protocol frozen in
``LOG.md`` ("Phase 5 Comparison Plan"):

- per system and (n, N): mean and sample std over seeds of test accuracy,
  train accuracy and accuracy gap (train - test), run counts, median
  wall-clock per run;
- for every system other than ``--reference``: the paired difference
  (reference - system) over the seeds both ran (identical training sets),
  its 95 % t-interval (df = pairs - 1) and the verdict ``reference higher``,
  ``system higher`` or ``no separation`` (interval excludes 0 and
  |difference| > ``TIE_TOLERANCE``);
- trivial references per n from the test labels of the classical runs
  (uniform guess 0.25, majority class).

Usage, from the paper folder::

    python utils/compare_baselines.py --name phase5_comparison \\
        --system "qubit QCNN" outdir/sweeps/<e1s>,outdir/sweeps/<p3> - \\
        --system "classical MLP" outdir/sweeps/<b2> classifier=mlp \\
        --reference "qubit QCNN"

``FILTER`` is ``-`` or comma-separated ``key=value`` pairs matched against
top-level ``metrics.json`` keys (values compared as strings).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from scipy import stats

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT_DIR.parents[1]), str(PROJECT_DIR)]

from lib.summary import load_metrics  # noqa: E402

TIE_TOLERANCE = 0.02
METRICS = ("test_accuracy", "train_accuracy", "generalization_gap_accuracy")


def _timestamp(text: str) -> dt.datetime:
    return dt.datetime.fromisoformat(text.replace("Z", "+00:00"))


def _parse_filter(text: str) -> dict[str, str]:
    if text == "-":
        return {}
    pairs = [item.split("=", 1) for item in text.split(",")]
    if any(len(pair) != 2 for pair in pairs):
        raise ValueError(f"Filter must be '-' or key=value[,key=value], got {text!r}")
    return dict(pairs)


def collect_runs(directories: list[Path], filters: dict[str, str]) -> dict:
    """Completed runs keyed by ``(n, N)`` then seed, plus expected counts."""
    runs: dict[tuple[int, int], dict[int, dict]] = defaultdict(dict)
    expected: dict[tuple[int, int], int] = defaultdict(int)
    for sweep_dir in directories:
        status = json.loads((sweep_dir / "sweep_status.json").read_text())
        for entry in status["runs"]:
            metrics_path = (
                sweep_dir / entry["metrics_path"] if entry.get("metrics_path") else None
            )
            if entry["status"] != "COMPLETED":
                raise ValueError(
                    f"{sweep_dir.name}: run {entry.get('run_id')} is {entry['status']}; "
                    "only complete sweeps enter the comparison"
                )
            metrics = load_metrics(metrics_path)
            if any(str(metrics.get(key)) != value for key, value in filters.items()):
                continue
            key = (int(metrics["n_qubits"]), int(metrics["n_train"]))
            seed = int(metrics["seed"])
            if seed in runs[key]:
                raise ValueError(f"Duplicate run for {key} seed {seed} in {sweep_dir}")
            final = metrics["final"]
            values = {metric: float(final[metric]) for metric in METRICS}
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(f"Non-finite metric in {metrics_path}")
            run_status = json.loads((sweep_dir / entry["run_status"]).read_text())
            values["wall_clock_s"] = (
                _timestamp(run_status["completed_at"])
                - _timestamp(run_status["started_at"])
            ).total_seconds()
            values["parameters"] = int(
                metrics.get("n_parameters") or metrics.get("n_angles")
            )
            confusion = final.get("test_confusion")
            if confusion is not None:
                values["test_label_counts"] = [sum(row) for row in confusion]
            runs[key][seed] = values
            expected[key] += 1
    if not runs:
        raise ValueError(f"No runs match {filters} in {directories}")
    return {"runs": runs, "expected": expected}


def _mean_std(values: list[float]) -> tuple[float, float | None]:
    return statistics.fmean(values), statistics.stdev(values) if len(
        values
    ) > 1 else None


def paired_difference(
    reference: dict[int, dict], other: dict[int, dict]
) -> dict | None:
    """Reference - other test accuracy over common seeds, with a 95 % t-interval."""
    seeds = sorted(set(reference) & set(other))
    if len(seeds) < 2:
        return None
    differences = [
        reference[seed]["test_accuracy"] - other[seed]["test_accuracy"]
        for seed in seeds
    ]
    mean, std = _mean_std(differences)
    half_width = stats.t.ppf(0.975, len(seeds) - 1) * std / math.sqrt(len(seeds))
    low, high = mean - half_width, mean + half_width
    separated = (low > 0 or high < 0) and abs(mean) > TIE_TOLERANCE
    if not separated:
        verdict = "no separation"
    else:
        verdict = "reference higher" if mean > 0 else "system higher"
    return {
        "seeds": seeds,
        "mean_difference": mean,
        "ci95": [low, high],
        "verdict": verdict,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--system",
        nargs=3,
        action="append",
        required=True,
        metavar=("LABEL", "DIRS", "FILTER"),
    )
    parser.add_argument("--reference", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args(argv)

    systems = {}
    for label, directories, filter_text in args.system:
        if label in systems:
            raise ValueError(f"Duplicate system label {label!r}")
        systems[label] = collect_runs(
            [Path(directory) for directory in directories.split(",")],
            _parse_filter(filter_text),
        )
    if args.reference not in systems:
        raise ValueError(f"Reference {args.reference!r} is not one of {list(systems)}")

    keys = sorted({key for system in systems.values() for key in system["runs"]})
    table = []
    for n_qubits, n_train in keys:
        row = {"n_qubits": n_qubits, "n_train": n_train, "systems": {}}
        reference_runs = systems[args.reference]["runs"].get((n_qubits, n_train), {})
        for label, system in systems.items():
            runs = system["runs"].get((n_qubits, n_train))
            if not runs:
                continue
            entry = {
                "runs": len(runs),
                "seeds": sorted(runs),
                "parameters": sorted({run["parameters"] for run in runs.values()}),
                "median_wall_clock_s": statistics.median(
                    run["wall_clock_s"] for run in runs.values()
                ),
            }
            for metric in METRICS:
                mean, std = _mean_std([run[metric] for run in runs.values()])
                entry[metric] = {"mean": mean, "std": std}
            if label != args.reference and reference_runs:
                entry["paired_vs_reference"] = paired_difference(reference_runs, runs)
            row["systems"][label] = entry
            label_counts = [
                run["test_label_counts"]
                for run in runs.values()
                if "test_label_counts" in run
            ]
            if label_counts and "trivial_references" not in row:
                counts = label_counts[0]
                row["trivial_references"] = {
                    "uniform_guess": 0.25,
                    "majority_class": max(counts) / sum(counts),
                    "test_label_counts": counts,
                }
        table.append(row)

    output = {
        "reference": args.reference,
        "tie_tolerance": TIE_TOLERANCE,
        "systems": {
            label: [str(d) for d in dirs.split(",")] for label, dirs, _ in args.system
        },
        "filters": {label: filter_text for label, _, filter_text in args.system},
        "table": table,
    }
    path = PROJECT_DIR / "results" / f"{args.name}.json"
    path.write_text(json.dumps(output, indent=2) + "\n")

    print(
        "| n | N | system | runs | params | test acc. | train acc. | acc. gap | "
        f"{args.reference} − system [95 % CI] | verdict | median s/run |"
    )
    print("|---|---|---|---:|---|---|---|---|---|---|---:|")
    for row in table:
        for label, entry in row["systems"].items():
            cells = []
            for metric in METRICS:
                std = entry[metric]["std"]
                cells.append(
                    f"{entry[metric]['mean']:.3f} ± {std:.3f}"
                    if std is not None
                    else f"{entry[metric]['mean']:.3f}"
                )
            paired = entry.get("paired_vs_reference")
            difference = (
                f"{paired['mean_difference']:+.3f} [{paired['ci95'][0]:+.3f}, {paired['ci95'][1]:+.3f}]"
                if paired
                else "—"
            )
            print(
                f"| {row['n_qubits']} | {row['n_train']} | {label} | {entry['runs']} | "
                f"{'/'.join(map(str, entry['parameters']))} | {' | '.join(cells)} | {difference} | "
                f"{paired['verdict'] if paired else '—'} | {entry['median_wall_clock_s']:.0f} |"
            )
        if "trivial_references" in row:
            trivial = row["trivial_references"]
            print(
                f"| {row['n_qubits']} | {row['n_train']} | majority class (test labels) | — | 0 | "
                f"{trivial['majority_class']:.3f} | — | — | — | — | — |"
            )
    print("saved", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
