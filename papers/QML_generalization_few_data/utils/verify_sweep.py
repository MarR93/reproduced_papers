"""Validate one sweep's evidence and print its result table and execution ledger.

Runs the experiment-logging validator over every run directory listed in
``sweep_status.json`` plus the sweep directory, then prints, from the
``summary.json`` the coordinator computed from ``metrics.json``:

- coverage (expected vs completed runs);
- one row per candidate with mean and sample standard deviation of the
  requested final metrics (full precision is in ``summary.json``);
- the execution ledger (candidate, seed, attempt, status, paths, command).

Usage, from the paper folder::

    python utils/verify_sweep.py outdir/sweeps/<sweep_id> \\
        --validator <path to validate_logging.py> \\
        --metrics test_accuracy train_accuracy --ledger
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--validator", required=True, type=Path)
    parser.add_argument("--metrics", nargs="+", required=True)
    parser.add_argument("--ledger", action="store_true")
    parser.add_argument("--no-require-training", action="store_true")
    args = parser.parse_args(argv)

    status = json.loads((args.sweep_dir / "sweep_status.json").read_text())
    run_dirs = [run["run_dir"] for run in status["runs"] if run["run_dir"]]
    command = [sys.executable, str(args.validator)]
    for run_dir in run_dirs:
        command += ["--run-dir", str(args.sweep_dir / run_dir)]
    command += ["--sweep-dir", str(args.sweep_dir), "--require-evaluation"]
    if not args.no_require_training:
        command.append("--require-training")
    result = subprocess.run(command, capture_output=True, text=True)
    print(
        f"validator exit={result.returncode}: {result.stdout.strip()} {result.stderr.strip()}"
    )

    print(
        f"sweep={status['sweep_id']} status={status['status']} expected={status['expected_runs']}"
    )
    summary_path = status["summary_path"]
    if summary_path is None:
        print("no summary (no run completed)")
        return 1
    summary = json.loads((args.sweep_dir / summary_path).read_text())
    print(
        f"coverage={summary['coverage']} completed={summary['completed_runs']}/"
        f"{summary['expected_runs']} selection={summary['selection']}"
    )
    header = "| Candidate | Runs | " + " | ".join(
        f"{metric} mean | std" for metric in args.metrics
    )
    print(header + " |")
    for label, variant in summary["variants"].items():
        cells = []
        for metric in args.metrics:
            values = variant["final_metrics"].get(metric)
            if values is None:
                cells.append("n/a | n/a")
                continue
            cells.append(f"{values['mean']:.6g} | {values['std']:.3g}")
        print(
            f"| {label} | {len(variant['seeds_completed'])}/{len(variant['seeds_planned'])} | "
            + " | ".join(cells)
            + " |"
        )
    if args.ledger:
        print("| Candidate | Seed | Attempt | Status | Run dir | Command |")
        for run in status["runs"]:
            print(
                f"| {run['candidate']} | {run['seed']} | 1 | {run['status']} | "
                f"{run['run_dir']} | `{run.get('command')}` |"
            )
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
