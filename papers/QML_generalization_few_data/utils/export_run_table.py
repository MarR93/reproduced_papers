"""Export one row per completed run of every complete sweep to a CSV table.

The notebook and README read this curated table (``results/run_table.csv``)
instead of the git-ignored ``outdir/`` run directories. Only sweeps whose
``sweep_status.json`` status is ``COMPLETED`` are exported; a sweep with any
other status (for example the failed first attempt of ``merlin_qcnn_n8``) is
listed on stdout and skipped. Every exported run must be ``COMPLETED`` with a
readable ``metrics.json``; anything else raises.

Usage, from the paper folder::

    python utils/export_run_table.py outdir/sweeps --output results/run_table.csv
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT_DIR.parents[1]), str(PROJECT_DIR)]

from lib.summary import load_metrics  # noqa: E402

RUN_KEYS = (
    "experiment",
    "backend",
    "classifier",
    "feature_estimation",
    "n_qubits",
    "n_modes",
    "n_train",
    "train_distribution",
    "initialization",
    "share_gates",
)
FINAL_KEYS = (
    "test_accuracy",
    "test_accuracy_shots",
    "train_accuracy",
    "validation_accuracy",
    "generalization_gap_accuracy",
    "generalization_gap_loss",
    "train_loss",
    "test_loss",
    "validation_loss",
    "train_objective",
    "frobenius_distance_to_qft",
    "frobenius_distance_to_target",
    "success",
    "iterations",
    "stop_reason",
)
COLUMNS = (
    ("sweep", "variant", "seed", "n_parameters")
    + RUN_KEYS
    + FINAL_KEYS
    + ("wall_clock_s",)
)


def _timestamp(text: str) -> dt.datetime:
    return dt.datetime.fromisoformat(text.replace("Z", "+00:00"))


def _parameter_count(metrics: dict) -> int | None:
    for key in ("n_parameters", "n_angles", "n_phases_T", "n_gates_T"):
        if metrics.get(key) is not None:
            return int(metrics[key])
    return None


def sweep_rows(sweep_dir: Path) -> list[dict]:
    """Rows of one complete sweep, in ledger order."""
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    rows = []
    for entry in status["runs"]:
        if entry["status"] != "COMPLETED" or not entry.get("metrics_path"):
            raise ValueError(
                f"{sweep_dir.name}: run {entry.get('run_id')} is not complete"
            )
        metrics = load_metrics(sweep_dir / entry["metrics_path"])
        run_status = json.loads((sweep_dir / entry["run_status"]).read_text())
        final = metrics["final"]
        row = {
            "sweep": sweep_dir.name,
            "variant": Path(entry["run_dir"]).parts[0],
            "seed": int(metrics["seed"]),
            "n_parameters": _parameter_count(metrics),
            "wall_clock_s": round(
                (
                    _timestamp(run_status["completed_at"])
                    - _timestamp(run_status["started_at"])
                ).total_seconds(),
                1,
            ),
        }
        row.update({key: metrics.get(key) for key in RUN_KEYS})
        row.update({key: final.get(key) for key in FINAL_KEYS})
        for key in FINAL_KEYS:
            value = row[key]
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"Non-finite {key} in {entry['metrics_path']}")
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sweeps_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    rows = []
    for sweep_dir in sorted(
        path for path in args.sweeps_root.iterdir() if path.is_dir()
    ):
        status = json.loads((sweep_dir / "sweep_status.json").read_text())["status"]
        if status != "COMPLETED":
            print(f"skipped {sweep_dir.name} (status {status})")
            continue
        sweep_rows_ = sweep_rows(sweep_dir)
        print(f"{sweep_dir.name}: {len(sweep_rows_)} runs")
        rows.extend(sweep_rows_)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {args.output} ({len(rows)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
