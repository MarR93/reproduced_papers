"""Success counts and N_min for a QFT-compiling sweep (paper Fig. 3a metric).

Reads every completed run's ``metrics.json`` listed in ``sweep_status.json``.
For each (n, training distribution, N) it counts (for a Phase 4
``photonic_compile`` sweep the ``n_qubits`` column holds the number of modes
``m`` and ``success`` refers to the teacher interferometer):

- ``fitted``: runs whose training objective reached the tolerance
  (``stop_reason == "train_objective_tolerance"``), i.e. the optimizer
  succeeded on the training data;
- ``success``: runs with phase-optimal ``||U - V||_F^2 < 1e-5`` (the paper's
  accurate-compilation criterion), i.e. the learned circuit is the QFT.

``N_min(k/R)`` is the smallest planned N with at least ``k`` successes out of
the ``R`` repetitions (paper: 1/8 and 7/8); ``None`` when no planned N
reaches it. Writes ``compile_success.csv`` and ``compile_nmin.json`` into the
sweep directory and prints both tables.

Usage, from the paper folder::

    python utils/compile_success_table.py outdir/sweeps/<sweep_id>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT_DIR.parents[1]), str(PROJECT_DIR)]

from lib.summary import load_metrics  # noqa: E402


def success_rows(sweep_dir: Path) -> tuple[list[dict], int]:
    """One row per (n, distribution, N) with counts; also the repetition count."""
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    groups: dict[tuple, dict] = defaultdict(
        lambda: {"planned": 0, "completed": 0, "fitted": 0, "success": 0}
    )
    seeds = set()
    for run in status["runs"]:
        seeds.add(run["seed"])
        if run["status"] != "COMPLETED":
            key = ("?", "?", run["candidate"])
            groups[key]["planned"] += 1
            continue
        metrics = load_metrics(sweep_dir / run["metrics_path"])
        size = (
            metrics["n_modes"]
            if metrics["experiment"] == "photonic_compile"
            else metrics["n_qubits"]
        )
        key = (size, metrics["train_distribution"], metrics["n_train"])
        group = groups[key]
        group["planned"] += 1
        group["completed"] += 1
        group["fitted"] += metrics["final"]["stop_reason"] in (
            "train_objective_tolerance",
            "tolerance",
        )
        group["success"] += bool(metrics["final"]["success"])
    rows = [
        {"n_qubits": key[0], "distribution": key[1], "n_train": key[2], **counts}
        for key, counts in sorted(groups.items(), key=lambda item: str(item[0]))
    ]
    return rows, len(seeds)


def n_min(rows: list[dict], repetitions: int) -> list[dict]:
    """Smallest N with at least 1 and at least ``repetitions - 1`` successes."""
    by_setting = defaultdict(list)
    for row in rows:
        if row["completed"] == row["planned"]:
            by_setting[(row["n_qubits"], row["distribution"])].append(row)
    table = []
    for (n_qubits, distribution), entries in sorted(by_setting.items()):
        entries.sort(key=lambda row: row["n_train"])
        first = next((r["n_train"] for r in entries if r["success"] >= 1), None)
        most = next(
            (r["n_train"] for r in entries if r["success"] >= repetitions - 1), None
        )
        table.append(
            {
                "n_qubits": n_qubits,
                "distribution": distribution,
                "planned_n_train": [r["n_train"] for r in entries],
                f"n_min_1of{repetitions}": first,
                f"n_min_{repetitions - 1}of{repetitions}": most,
            }
        )
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sweep_dir", type=Path)
    args = parser.parse_args(argv)
    rows, repetitions = success_rows(args.sweep_dir)
    with (args.sweep_dir / "compile_success.csv").open("w", encoding="utf-8") as handle:
        handle.write("n_qubits,distribution,n_train,planned,completed,fitted,success\n")
        for row in rows:
            handle.write(
                ",".join(
                    str(row[key])
                    for key in (
                        "n_qubits",
                        "distribution",
                        "n_train",
                        "planned",
                        "completed",
                        "fitted",
                        "success",
                    )
                )
                + "\n"
            )
    table = n_min(rows, repetitions)
    (args.sweep_dir / "compile_nmin.json").write_text(
        json.dumps(table, indent=2) + "\n"
    )
    print("| n | distribution | N | completed/planned | fitted | success |")
    for row in rows:
        print(
            f"| {row['n_qubits']} | {row['distribution']} | {row['n_train']} | "
            f"{row['completed']}/{row['planned']} | {row['fitted']} | {row['success']} |"
        )
    for entry in table:
        print(entry)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
